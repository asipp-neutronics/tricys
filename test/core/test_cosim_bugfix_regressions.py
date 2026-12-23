# -*- coding: utf-8 -*-
"""Regression unit tests for Layer 3 multiscale co-simulation bug fixes.

Covers all high-priority fixes ported back from the Layer 3 benchmark audit:
  1. offline_table near-duplicate OpenModelica event timestamp sanitization.
  2. DWSIM build_dwsim_flowsheet ColumnSpec.SpecType explicit enum binding.
  3. Parameter-injection run_h2iso_wang2022 tritium-basis tau_T & override patching.
  4. Generic_ISS.mo outer time_scale compliance.
  5. online_cosim standalone FMU system-level component modifier recovery.
  6. FESTIM divertor exact 1D FEM volume integration & from_CL/from_CPS conservation.
  7. OnlineGlobalAuditor -> SafetyAuditorPlugin closed-loop external inventory reporting.

Pure Python (no OMC, FESTIM, DWSIM, or OMSimulator needed), selected by CI ``build_test``.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import sys
import tempfile
import types
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tricys.online_cosim.runtime import (
    eval_numeric_modifier_expr,
    extract_component_modifiers,
)
from tricys.online_cosim.schema import TrackResult, UnifiedStateVector
from tricys.plugins.auditor.offline import AuditorConfig
from tricys.plugins.auditor.online import OnlineGlobalAuditor
from tricys.plugins.safety_plugin import SafetyAuditorPlugin
from tricys.simulation.engines.offline_table import (
    clean_monotonic_time_series,
    sanitize_cosim_table_csv,
)
from tricys.workflow.context import PipelineContext

pytestmark = pytest.mark.build_test

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Offline Table: near-duplicate OpenModelica event timestamps
# ---------------------------------------------------------------------------
def test_clean_monotonic_time_series_collapses_near_duplicates_keeping_post_event():
    df = pd.DataFrame(
        {
            "time": [0.0, 9.0 - 1e-15, 9.0, 9.0 + 1e-15, 10.0, float("nan")],
            "val": [1.0, 10.0, 15.0, 20.0, 30.0, 99.0],
        }
    )
    cleaned = clean_monotonic_time_series(df, time_col="time", min_dt=1e-9)
    assert len(cleaned) == 3
    assert cleaned["time"].tolist() == pytest.approx([0.0, 9.0, 10.0], abs=1e-12)
    # Must preserve the post-event (last) value at the t = 9.0 cluster
    assert cleaned["val"].tolist() == [1.0, 20.0, 30.0]


def test_sanitize_cosim_table_csv_enforces_strictly_increasing_time():
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "table.csv")
        pd.DataFrame(
            [
                [0.0, 1.0, 2.0],
                [9.0 - 1e-15, 3.0, 4.0],
                [9.0, 5.0, 6.0],
                [10.0, 7.0, 8.0],
            ]
        ).to_csv(csv_path, index=False, header=False)

        sanitize_cosim_table_csv(csv_path, min_dt=1e-9)
        reloaded = pd.read_csv(csv_path, header=None)
        assert len(reloaded) == 3
        assert reloaded.iloc[1, 1] == 5.0
        t = reloaded.iloc[:, 0].to_numpy(dtype=float)
        assert np.all(np.diff(t) > 1e-9)


# ---------------------------------------------------------------------------
# 2. DWSIM build_dwsim_flowsheet: explicit ColumnSpec.SpecType enum binding
# ---------------------------------------------------------------------------
def test_build_dwsim_apply_column_spec_binds_stream_ratio_not_heat_duty():
    mod = _load_module_from_path(
        "build_dwsim_flowsheet",
        _REPO_ROOT / "script" / "dwsim" / "build_dwsim_flowsheet.py",
    )

    class _FakeSpecType(Enum):
        Heat_Duty = 0
        Product_Molar_Flow_Rate = 1
        Stream_Ratio = 2
        Temperature = 3

    cond_spec = SimpleNamespace(SType=None, SpecValue=None, SpecUnit="kW")
    reb_spec = SimpleNamespace(SType=None, SpecValue=None, SpecUnit="kW")

    mod.apply_column_spec(cond_spec, ("R", 3.0, "mol/mol", ""), _FakeSpecType)
    mod.apply_column_spec(reb_spec, ("B", 0.003, "mol/s", ""), _FakeSpecType)

    assert cond_spec.SType == _FakeSpecType.Stream_Ratio
    assert cond_spec.SpecValue == pytest.approx(3.0)
    assert reb_spec.SType == _FakeSpecType.Product_Molar_Flow_Rate
    assert reb_spec.SpecValue == pytest.approx(0.003)
    assert reb_spec.SpecUnit == "mol/s"

    with pytest.raises(ValueError, match="Unsupported"):
        mod.apply_column_spec(cond_spec, ("UNKNOWN", 1.0, "", ""), _FakeSpecType)


# ---------------------------------------------------------------------------
# 3. Parameter Injection: tritium-basis tau_T & override_cycle.txt patching
# ---------------------------------------------------------------------------
def test_h2iso_tritium_residence_time_avoids_total_flow_dilution():
    mod = _load_module_from_path(
        "run_h2iso_wang2022",
        _REPO_ROOT
        / "tricys"
        / "example"
        / "example_data"
        / "v2_examples"
        / "10_cosim_parameter_injection"
        / "run_h2iso_wang2022.py",
    )

    # Tritium-lean column: 99 mol/h H2 + 1 mol/h HT -> 0.5 mol/h T2 eq = 3.01604928 g T/h
    # Tritium inventory = 6.03209856 g T -> exact tau_T = 2.0 h
    # (Dividing by total H+D+T mass flow ~203.6 g/h would give ~0.03 h, a 67x error!)
    actual = {
        "top_flow_mol_h": 99.0,
        "bottom_flow_mol_h": 1.0,
        "top_composition": {"H2": 1.0},
        "bottom_composition": {"HT": 1.0},
        "inventory": {"total_grams": 6.03209856},
    }
    tau_t = mod.compute_tritium_residence_time_h(actual)
    assert tau_t == pytest.approx(2.0, rel=1e-5)

    # Patch override content carrying wrong tau=1.0
    raw_override = (
        "o_iss.core.CD1.T_top=20.0\n"
        "o_iss.core.CD1.tau=1.000000\n"
        "i_iss.core.CD2.tau=0.020000\n"
    )
    isso_data = {"columns": {"CD1": {"actual_results": actual}}}
    issi_data = {
        "columns": {
            "CD2": {
                "actual_results": {
                    "top_flow_mol_h": 10.0,
                    "bottom_flow_mol_h": 10.0,
                    "top_composition": {"D2": 1.0},
                    "bottom_composition": {"T2": 1.0},
                    "inventory": {
                        "total_grams": 30.1604928
                    },  # 5 mol T2 / 10 mol/h = 0.5 h
                }
            }
        }
    }
    patched = mod.patch_override_tau_tritium(raw_override, issi_data, isso_data)
    assert "o_iss.core.CD1.tau=2.000000" in patched
    assert "i_iss.core.CD2.tau=0.500000" in patched


def test_h2iso_missing_inventory_or_feed_raises_by_default(caplog):
    mod = _load_module_from_path(
        "run_h2iso_wang2022",
        _REPO_ROOT
        / "tricys"
        / "example"
        / "example_data"
        / "v2_examples"
        / "10_cosim_parameter_injection"
        / "run_h2iso_wang2022.py",
    )
    missing_inventory = {"inventory": {"total_grams": 0.0}}
    with pytest.raises(ValueError, match="inventory must be positive"):
        mod.compute_tritium_residence_time_h(missing_inventory)

    nan_inventory = {"inventory": {"total_grams": float("nan")}}
    with pytest.raises(ValueError, match="inventory must be positive"):
        mod.compute_tritium_residence_time_h(nan_inventory)

    zero_feed = {
        "top_flow_mol_h": 10.0,
        "bottom_flow_mol_h": 10.0,
        "top_composition": {"D2": 1.0},
        "bottom_composition": {"D2": 1.0},
        "inventory": {"total_grams": 1.0},
    }
    with pytest.raises(ValueError, match="feed rate must be positive"):
        mod.compute_tritium_residence_time_h(zero_feed)

    # The old default is only available when the caller explicitly opts in.
    with caplog.at_level(logging.WARNING, logger="h2iso_wang2022"):
        fallback = mod.compute_tritium_residence_time_h(
            missing_inventory, allow_default=True, default_tau_h=0.05
        )
    assert fallback == pytest.approx(0.05)
    assert any("default tau_T" in r.getMessage() for r in caplog.records)


def test_patch_override_warns_and_skips_zero_inventory_columns(caplog):
    mod = _load_module_from_path(
        "run_h2iso_wang2022",
        _REPO_ROOT
        / "tricys"
        / "example"
        / "example_data"
        / "v2_examples"
        / "10_cosim_parameter_injection"
        / "run_h2iso_wang2022.py",
    )
    raw_override = "o_iss.core.CD1.tau=1.000000\n"
    data = {"columns": {"CD1": {"actual_results": {"inventory": {"total_grams": 0.0}}}}}

    with caplog.at_level(logging.WARNING, logger="h2iso_wang2022"):
        patched = mod.patch_override_tau_tritium(raw_override, {}, data)

    assert patched == raw_override
    assert any("no tritium inventory" in r.getMessage() for r in caplog.records)


def test_extract_flowsheet_column_data_propagates_inventory_failure(monkeypatch):
    mod = _load_module_from_path(
        "run_h2iso_wang2022",
        _REPO_ROOT
        / "tricys"
        / "example"
        / "example_data"
        / "v2_examples"
        / "10_cosim_parameter_injection"
        / "run_h2iso_wang2022.py",
    )
    fake_h2iso = types.ModuleType("h2iso")
    fake_species = types.ModuleType("h2iso.species")
    fake_species.SPECIES_ORDER = ["H2", "HD", "D2", "HT", "DT", "T2"]
    fake_inventory = types.ModuleType("h2iso.inventory")
    fake_calculator = types.ModuleType("h2iso.inventory.calculator")

    def _boom(*args, **kwargs):
        raise RuntimeError("inventory calculator exploded")

    fake_calculator.evaluate_flowsheet_inventory = _boom
    fake_inventory.calculator = fake_calculator
    fake_h2iso.species = fake_species
    fake_h2iso.inventory = fake_inventory
    monkeypatch.setitem(sys.modules, "h2iso", fake_h2iso)
    monkeypatch.setitem(sys.modules, "h2iso.species", fake_species)
    monkeypatch.setitem(sys.modules, "h2iso.inventory", fake_inventory)
    monkeypatch.setitem(sys.modules, "h2iso.inventory.calculator", fake_calculator)

    solver = SimpleNamespace(streams={})
    res = SimpleNamespace(
        column_results={"CD1": SimpleNamespace(T_profile=[20.0, 25.0])}
    )
    with pytest.raises(RuntimeError, match="inventory calculator exploded"):
        mod.extract_flowsheet_column_data(solver, res, cfg=object())


def test_extract_zero_tritium_column_leaves_tau_unset_without_fabricating_default(
    monkeypatch, caplog
):
    mod = _load_module_from_path(
        "run_h2iso_wang2022",
        _REPO_ROOT
        / "tricys"
        / "example"
        / "example_data"
        / "v2_examples"
        / "10_cosim_parameter_injection"
        / "run_h2iso_wang2022.py",
    )
    fake_h2iso = types.ModuleType("h2iso")
    fake_species = types.ModuleType("h2iso.species")
    fake_species.SPECIES_ORDER = ["H2", "HD", "D2", "HT", "DT", "T2"]
    fake_inventory = types.ModuleType("h2iso.inventory")
    fake_calculator = types.ModuleType("h2iso.inventory.calculator")
    fake_calculator.evaluate_flowsheet_inventory = lambda *a, **k: SimpleNamespace(
        columns={"CD1": SimpleNamespace(total_grams=0.0, total_mol=0.0)}
    )
    fake_inventory.calculator = fake_calculator
    fake_h2iso.species = fake_species
    fake_h2iso.inventory = fake_inventory
    monkeypatch.setitem(sys.modules, "h2iso", fake_h2iso)
    monkeypatch.setitem(sys.modules, "h2iso.species", fake_species)
    monkeypatch.setitem(sys.modules, "h2iso.inventory", fake_inventory)
    monkeypatch.setitem(sys.modules, "h2iso.inventory.calculator", fake_calculator)

    solver = SimpleNamespace(streams={})
    res = SimpleNamespace(
        column_results={"CD1": SimpleNamespace(T_profile=[20.0, 25.0])}
    )
    with caplog.at_level(logging.WARNING, logger="h2iso_wang2022"):
        data = mod.extract_flowsheet_column_data(solver, res, cfg=object())

    actual = data["columns"]["CD1"]["actual_results"]
    assert actual["tau_tritium_h"] is None
    messages = " | ".join(r.getMessage() for r in caplog.records)
    assert "no default is fabricated" in messages


# ---------------------------------------------------------------------------
# 4. Generic_ISS.mo: outer time_scale compliance
# ---------------------------------------------------------------------------
def test_generic_iss_mo_scales_derivatives_by_outer_time_scale():
    mo_path = (
        _REPO_ROOT
        / "tricys"
        / "example"
        / "example_data"
        / "v2_examples"
        / "10_cosim_parameter_injection"
        / "Generic_ISS.mo"
    )
    text = mo_path.read_text(encoding="utf-8")
    assert text.count("outer parameter Real time_scale") >= 2
    assert "der(I[i]) = (feed[i] - outflow[i]) / time_scale;" in text
    assert "der(I[i]) = (feed[i] - flow_hold[i]) / time_scale;" in text


# ---------------------------------------------------------------------------
# 5. Online Step: standalone FMU system-level component modifier recovery
# ---------------------------------------------------------------------------
def test_eval_numeric_modifier_expr_and_extract_component_modifiers():
    assert eval_numeric_modifier_expr("= 9.60984", time_scale=1.0) == pytest.approx(
        9.60984
    )
    assert eval_numeric_modifier_expr(
        "= 10 * time_scale", time_scale=3600.0
    ) == pytest.approx(36000.0)
    assert eval_numeric_modifier_expr(
        "= 10 * time_scale", time_scale=1.0
    ) == pytest.approx(10.0)
    assert eval_numeric_modifier_expr("= unknown_symbol", time_scale=1.0) is None
    assert eval_numeric_modifier_expr("__import__('os').system('id')") is None

    class _FakeOMC:
        def sendExpression(self, expr: str):
            if expr == 'getComponentModifierNames(example_model.Cycle, "pulseSource")':
                return ("amplitude", "period", "width")
            mapping = {
                "getComponentModifierValue(example_model.Cycle, pulseSource.amplitude)": "9.60984",
                "getComponentModifierValue(example_model.Cycle, pulseSource.period)": "10*time_scale",
                "getComponentModifierValue(example_model.Cycle, pulseSource.width)": "90",
            }
            return mapping.get(expr, "")

    mods_hr = extract_component_modifiers(
        _FakeOMC(), "example_model.Cycle", "pulseSource", time_scale=1.0
    )
    assert mods_hr == {
        "pulseSource.amplitude": pytest.approx(9.60984),
        "pulseSource.period": pytest.approx(10.0),
        "pulseSource.width": pytest.approx(90.0),
    }

    mods_sec = extract_component_modifiers(
        _FakeOMC(), "example_model.Cycle", "pulseSource", time_scale=3600.0
    )
    assert mods_sec["pulseSource.period"] == pytest.approx(36000.0)


def test_extract_component_modifiers_warns_instead_of_silently_dropping(caplog):
    class _FakeOMC:
        def __init__(self):
            self.dead = False

        def sendExpression(self, expr: str):
            if self.dead:
                raise RuntimeError("omc gone")
            if expr == 'getComponentModifierNames(example_model.Cycle, "pulseSource")':
                return (
                    "amplitude",
                    "period",
                    "broken",
                    "math_call",
                    "tag",
                    "enabled",
                    "py_bool",
                )
            mapping = {
                "getComponentModifierValue(example_model.Cycle, pulseSource.amplitude)": "9.6",
                "getComponentModifierValue(example_model.Cycle, pulseSource.period)": "10*time_scale",
                "getComponentModifierValue(example_model.Cycle, pulseSource.broken)": "unknown_symbol",
                "getComponentModifierValue(example_model.Cycle, pulseSource.math_call)": "sqrt(2)",
                "getComponentModifierValue(example_model.Cycle, pulseSource.tag)": '"abc"',
                "getComponentModifierValue(example_model.Cycle, pulseSource.enabled)": "true",
                "getComponentModifierValue(example_model.Cycle, pulseSource.py_bool)": "True",
            }
            return mapping.get(expr, "")

    with caplog.at_level(logging.WARNING, logger="tricys.online_cosim.runtime"):
        mods = extract_component_modifiers(
            _FakeOMC(), "example_model.Cycle", "pulseSource", time_scale=1.0
        )

    assert mods["pulseSource.amplitude"] == pytest.approx(9.6)
    assert mods["pulseSource.period"] == pytest.approx(10.0)
    assert "pulseSource.broken" not in mods
    assert "pulseSource.math_call" not in mods
    warnings = " | ".join(
        r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
    )
    assert "unknown_symbol" in warnings
    assert "sqrt(2)" in warnings
    # Non-scalar modifiers are valid Modelica, not numeric scalars: no warning flood.
    assert "pulseSource.tag" not in warnings
    assert "pulseSource.enabled" not in warnings
    assert "pulseSource.py_bool" not in warnings

    dead = _FakeOMC()
    dead.dead = True
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="tricys.online_cosim.runtime"):
        mods_dead = extract_component_modifiers(
            dead, "example_model.Cycle", "pulseSource", time_scale=1.0
        )
    assert mods_dead == {}
    assert any(
        "Could not inspect component modifiers" in r.getMessage()
        for r in caplog.records
    )


# ---------------------------------------------------------------------------
# 6. FESTIM Divertor Processor: exact 1D FEM integral & coolant return conservation
# ---------------------------------------------------------------------------
def test_festim_div_processor_exact_1d_integral_and_coolant_return_conservation():
    mod = _load_module_from_path(
        "festim_div_processor",
        _REPO_ROOT
        / "tricys"
        / "example"
        / "example_data"
        / "v2_examples"
        / "09_cosim_online_step"
        / "festim_div_processor.py",
    )

    # Non-uniform mesh matching MonoblockFEMModel: 4 mm W + 1 mm Cu + 1.5 mm CuCrZr
    x_m = np.concatenate(
        [
            np.linspace(0.0, 0.004, 15),
            np.linspace(0.004, 0.005, 6)[1:],
            np.linspace(0.005, 0.0065, 10)[1:],
        ]
    )
    c_mob = np.full_like(x_m, 1.0e20)
    c_trap = np.where(x_m <= 0.004001, 2.0e20, 0.0)
    area_m2 = 140.0

    inv_g = mod.integrate_1d_tritium_inventory_g(
        x_m, c_mob, c_trap, area_m2=area_m2, w_thickness_m=0.004
    )
    expected_atoms_per_m2 = 1.0e20 * 0.0065 + 2.0e20 * 0.004
    expected_g = expected_atoms_per_m2 * (area_m2 * mod.M_T / mod.N_A)
    assert inv_g == pytest.approx(expected_g, rel=1e-10)

    # Processor must conserve from_CL and from_CPS return streams into to_CL
    class _StubFEM:
        def step(self, from_plasma_gh, dt_s):
            return {
                "to_CL": [0.001, 0.002, 0.0, 0.0, 0.0],
                "inventory_g": 0.0808,
            }

        def get_microscopic_profiles(self):
            return {}

    proc = mod.FESTIMDivertorProcessor(area_m2=140.0, T_K=600.0)
    proc.fem_model = _StubFEM()

    req = UnifiedStateVector(
        component_name="div",
        step_id=1,
        seq_id=1,
        current_time_h=1.0,
        dt_slow_h=0.05,
        boundary_inputs={
            "from_plasma": [0.05, 0.0, 0.0, 0.0, 0.0],
            "from_CL": [0.0025, 0.001, 0.0, 0.0, 0.0],
            "from_CPS": [0.00125, 0.0005, 0.0, 0.0, 0.0],
        },
    )
    res: TrackResult = proc.process(req)
    assert res.outputs["to_CL"][0] == pytest.approx(0.001 + 0.0025 + 0.00125)
    assert res.outputs["to_CL"][1] == pytest.approx(0.002 + 0.001 + 0.0005)
    assert proc.get_mass_inventory() == pytest.approx(0.0808)


# ---------------------------------------------------------------------------
# 7. OnlineGlobalAuditor -> SafetyAuditorPlugin external processor inventory
# ---------------------------------------------------------------------------
def test_safety_auditor_plugin_uses_online_global_auditor_report():
    class _FakeRuntime:
        def __init__(self, inv_val: float):
            self.inv_val = inv_val

        def get_value(self, system_name, comp_name, var_name):
            return self.inv_val

    auditor = OnlineGlobalAuditor(
        AuditorConfig(enabled=True, inventory_patterns=["sds.I?1?"])
    )
    auditor.inv_bindings = [("sds", "I[1]")]
    runtime = _FakeRuntime(3000.0)
    auditor._finalize_initialization(runtime, "default", 0.0)

    # Simulate 0.0808 g retained inside external FESTIM divertor processor
    runtime.inv_val = 2999.9192
    auditor.execute_audit_step(
        runtime,
        dt=1.0,
        system_name="default",
        processor_inventory=0.0808,
        processor_decay_rate=0.0,
    )
    online_report = auditor.to_report_dict()
    assert online_report["status"] == "success"
    assert online_report["fmu_final_inventory"] == pytest.approx(2999.9192)
    assert online_report["processor_final_inventory"] == pytest.approx(0.0808)
    assert online_report["final_inventory"] == pytest.approx(3000.0)
    assert online_report["mass_balance_error"] == pytest.approx(0.0, abs=1e-9)

    with tempfile.TemporaryDirectory() as tmpdir:
        ctx = PipelineContext(
            config={
                "task": {
                    "auditor": {
                        "enabled": True,
                        "patterns": {"inventory": ["*.I?1?"]},
                    }
                }
            },
            base_dir=tmpdir,
            results_dir=tmpdir,
        )
        ctx.set_metadata(
            "online_cosim_result",
            {"online_audit_report": online_report},
        )

        plugin = SafetyAuditorPlugin()
        plugin.run(ctx)

        report_file = Path(tmpdir) / "auditor_report.json"
        assert report_file.exists()
        saved = json.loads(report_file.read_text(encoding="utf-8"))
        assert saved["source"] == "online_global_auditor"
        assert saved["processor_final_inventory"] == pytest.approx(0.0808)
        assert saved["mass_balance_error"] == pytest.approx(0.0, abs=1e-9)
        assert ctx.get_metadata("auditor_report")[
            "mass_balance_error"
        ] == pytest.approx(0.0, abs=1e-9)
