# -*- coding: utf-8 -*-
"""Unit tests for DWSIM ISS co-simulation handler."""

import importlib.util
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

_HANDLER_PATH = (
    Path(__file__).resolve().parent.parent
    / "tricys"
    / "example"
    / "example_data"
    / "v2_examples"
    / "08_cosim_offline_table"
    / "dwsim_iss_handler.py"
)
_spec = importlib.util.spec_from_file_location("dwsim_iss_handler", _HANDLER_PATH)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)

DwsimEnhanced = _module.DwsimEnhanced
run_dwsim_simulation = _module.run_dwsim_simulation

# These are pure-python unit tests (no DWSIM/pythonnet/OMC needed), so they are
# safe to run in the lightweight `build_test` CI job.
pytestmark = pytest.mark.build_test


def test_dwsim_enhanced_surrogate_fallback():
    """Verify DwsimEnhanced surrogate model computes reasonable isotopic separation."""
    handler = DwsimEnhanced(flowsheet_path="non_existent_flowsheet.dwxmz")
    assert handler.is_fallback is True

    # Feed: 100 mol/h with equal H, D, T
    # EH = 1/3, ED = 1/3, ET = 1/3
    eh, ed, et = 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
    ratios = [
        eh**2,
        2 * eh * ed,
        ed**2,
        2 * eh * et,
        2 * ed * et,
        et**2,
        100.0,
    ]
    handler.set_composition(ratios)
    handler.run_step()
    res = handler.get_stream_results()

    assert "WDS" in res
    assert "SDST2" in res
    assert "SDSD2" in res

    # WDS should be predominantly Protium (H)
    assert res["WDS"][0] > res["WDS"][2]
    # SDST2 should be predominantly Tritium (T)
    assert res["SDST2"][2] > res["SDST2"][0]
    # SDSD2 should be predominantly Deuterium (D)
    assert res["SDSD2"][1] > res["SDSD2"][0]

    handler.close()


def test_run_dwsim_simulation_offline_table():
    """Verify run_dwsim_simulation runs 2-stage offline-table workflow properly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        input_csv = os.path.join(tmpdir, "primary_inputs.csv")
        output_csv = os.path.join(tmpdir, "dwsim_outputs.csv")

        # Create mock primary input data from OpenModelica
        # time in hours: 0.0, 0.05, 0.1, ... 2.0
        times = [i * 0.05 for i in range(41)]
        df_in = pd.DataFrame(
            {
                "time": times,
                "tep_fcu.outflow[1]": [10.0] * len(times),  # T (g/h)
                "tep_fcu.outflow[2]": [20.0] * len(times),  # D (g/h)
                "tep_fcu.outflow[3]": [5.0] * len(times),  # H (g/h)
            }
        )
        df_in.to_csv(input_csv, index=False)

        res_mapping = run_dwsim_simulation(
            temp_input_csv=input_csv,
            temp_output_csv=output_csv,
            flowsheet_path="mock.dwxmz",
            base=5.0,
            retime=6,  # 6 min delay
            time_step=3,  # 3 min step
            min_stable_steps=50,
        )

        assert os.path.exists(output_csv)
        assert "to_SDS" in res_mapping
        assert "to_WDS" in res_mapping
        assert res_mapping["to_SDS"] == "{1,2,3,4,1,1}"
        assert res_mapping["to_WDS"] == "{1,5,6,7,1,1}"

        # Modelica CombiTimeTable with tableOnFile=true requires pure numerical data (header=False)
        out_df = pd.read_csv(output_csv, header=None)
        assert out_df.shape[1] == 7  # Time + 3 to_SDS ports + 3 to_WDS ports
        assert len(out_df) > 0
        # Check first column is time
        assert out_df.iloc[0, 0] == 0.0


def test_run_dwsim_simulation_mass_conservation_no_2x_inflation():
    """Steady-state output mass flow must equal 1.0x input (regression for 2.0x atomic/diatomic bug)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        input_csv = os.path.join(tmpdir, "primary_inputs.csv")
        output_csv = os.path.join(tmpdir, "dwsim_outputs.csv")
        audit_csv = os.path.join(tmpdir, "dwsim_audit.csv")

        # 60 steps at 3 min (0.05 h) -> 3.0 h total, enough to fill base=1.0 mol and reach steady state
        times = [round(i * 0.05, 6) for i in range(61)]
        t_in, d_in, h_in = 100.0, 50.0, 10.0  # g/h
        df_in = pd.DataFrame(
            {
                "time": times,
                "tep_fcu.outflow[1]": [t_in] * len(times),
                "tep_fcu.outflow[2]": [d_in] * len(times),
                "tep_fcu.outflow[3]": [h_in] * len(times),
            }
        )
        df_in.to_csv(input_csv, index=False)

        run_dwsim_simulation(
            temp_input_csv=input_csv,
            temp_output_csv=output_csv,
            dwsim_results_csv=audit_csv,
            flowsheet_path="mock.dwxmz",
            base=1.0,
            retime=6,  # 2 steps delay
            time_step=3,
            min_stable_steps=200,
        )

        out_df = pd.read_csv(output_csv, header=None)
        last = out_df.iloc[-1]
        # Total steady-state outflow (to_SDS + to_WDS) must match input to 1e-6 (not 2x!)
        assert last[1] + last[4] == pytest.approx(t_in, rel=1e-6)
        assert last[2] + last[5] == pytest.approx(d_in, rel=1e-6)
        assert last[3] + last[6] == pytest.approx(h_in, rel=1e-6)

        audit_df = pd.read_csv(audit_csv)
        # No spurious negative inventory growth at steady state
        assert audit_df["delta_I_T"].iloc[-1] == pytest.approx(0.0, abs=1e-6)
        assert audit_df["delta_I_D"].iloc[-1] == pytest.approx(0.0, abs=1e-6)
        assert audit_df["delta_I_H"].iloc[-1] == pytest.approx(0.0, abs=1e-6)


def test_run_dwsim_simulation_handles_near_duplicate_event_timestamps():
    """Near-duplicate (~1e-15) OpenModelica event timestamps must not leak into CombiTimeTable CSV."""
    with tempfile.TemporaryDirectory() as tmpdir:
        input_csv = os.path.join(tmpdir, "primary_inputs.csv")
        output_csv = os.path.join(tmpdir, "dwsim_outputs.csv")

        times = [0.0, 0.05, 0.10 - 1e-15, 0.10, 0.10 + 1e-15, 0.15, 0.20]
        df_in = pd.DataFrame(
            {
                "time": times,
                "tep_fcu.outflow[1]": [10.0, 10.0, 10.0, 20.0, 25.0, 25.0, 25.0],
                "tep_fcu.outflow[2]": [20.0] * len(times),
                "tep_fcu.outflow[3]": [5.0] * len(times),
            }
        )
        df_in.to_csv(input_csv, index=False)

        run_dwsim_simulation(
            temp_input_csv=input_csv,
            temp_output_csv=output_csv,
            flowsheet_path="mock.dwxmz",
            base=0.0,
            retime=0,
            time_step=3,
            min_stable_steps=200,
        )

        out_df = pd.read_csv(output_csv, header=None)
        t_out = out_df.iloc[:, 0].to_numpy(dtype=float)
        assert len(t_out) == 5
        assert (t_out[1:] - t_out[:-1] > 1e-9).all()


def test_dwsim_enhanced_native_material_stream_api():
    """Verify native DWSIM 9.0.5 MaterialStream API binding sets and reads canonical compound names."""

    class _FakeCompound:
        def __init__(self, flow: float = 0.0):
            self.MolarFlow = flow
            self.MoleFraction = 0.0

    class _FakeCompoundDict(dict):
        def ContainsKey(self, key: str) -> bool:
            return key in self

    class _FakePhase:
        def __init__(self):
            self.Compounds = _FakeCompoundDict(
                {
                    name: _FakeCompound()
                    for name in ("Hydrogen", "HD", "Deuterium", "HT", "DT", "Tritium")
                }
            )

    class _FakeMaterialStream:
        def __init__(self):
            self.Phases = [_FakePhase()]
            self._molar_flow = 0.0

        def GetAsObject(self):
            return self

        def SetMolarFlow(self, val: float) -> None:
            self._molar_flow = float(val)

        def GetMolarFlow(self) -> float:
            return self._molar_flow

        def SetOverallCompoundMolarFlow(self, comp: str, val: float) -> None:
            self.Phases[0].Compounds[comp].MolarFlow = float(val)

    class _FakeSim:
        def __init__(self):
            self.streams = {
                "FROMTEP": _FakeMaterialStream(),
                "WDS": _FakeMaterialStream(),
                "SDST2": _FakeMaterialStream(),
                "SDSD2": _FakeMaterialStream(),
            }

        def GetFlowsheetSimulationObject(self, name: str):
            return self.streams[name]

    handler = DwsimEnhanced(flowsheet_path="non_existent_flowsheet.dwxmz")
    fake_sim = _FakeSim()
    handler.sim = fake_sim
    handler.is_fallback = False

    # Feed: 10 mol/h H2 + 20 mol/h DT + 30 mol/h T2 -> total 60 mol/h
    ratios = [10 / 60, 0.0, 0.0, 0.0, 20 / 60, 30 / 60, 60.0]
    handler.set_composition(ratios)

    feed = fake_sim.streams["FROMTEP"]
    assert feed.GetMolarFlow() == pytest.approx(60.0 / 3600.0)
    assert feed.Phases[0].Compounds["Hydrogen"].MolarFlow == pytest.approx(
        10.0 / 3600.0
    )
    assert feed.Phases[0].Compounds["DT"].MolarFlow == pytest.approx(20.0 / 3600.0)
    assert feed.Phases[0].Compounds["Tritium"].MolarFlow == pytest.approx(30.0 / 3600.0)

    # Route H2 -> WDS, DT -> SDSD2, T2 -> SDST2
    fake_sim.streams["WDS"].SetOverallCompoundMolarFlow("Hydrogen", 10.0 / 3600.0)
    fake_sim.streams["SDSD2"].SetOverallCompoundMolarFlow("DT", 20.0 / 3600.0)
    fake_sim.streams["SDST2"].SetOverallCompoundMolarFlow("Tritium", 30.0 / 3600.0)

    res = handler.get_stream_results()
    assert res["WDS"][0] == pytest.approx(2 * 10.0 * handler.M_H)
    assert res["SDSD2"][1] == pytest.approx(20.0 * handler.M_D)
    assert res["SDSD2"][2] == pytest.approx(20.0 * handler.M_T)
    assert res["SDST2"][2] == pytest.approx(2 * 30.0 * handler.M_T)


def test_dwsim_native_failures_raise_instead_of_surrogate():
    """A native DWSIM failure must not silently fall back to the surrogate model."""

    class _BrokenStream:
        def GetAsObject(self):
            return self

        def SetMolarFlow(self, val: float) -> None:
            raise RuntimeError("write failed")

        def GetMolarFlow(self) -> float:
            raise RuntimeError("read failed")

        Phases = [SimpleNamespace(Compounds={})]

    class _FakeSim:
        def GetFlowsheetSimulationObject(self, name: str):
            return _BrokenStream()

    handler = DwsimEnhanced(flowsheet_path="non_existent_flowsheet.dwxmz")
    handler.sim = _FakeSim()
    handler.is_fallback = False
    handler.interop = SimpleNamespace(
        CalculateFlowsheet2=lambda sim: ["convergence failed"]
    )

    with pytest.raises(RuntimeError, match="Failed setting DWSIM native stream values"):
        handler.set_composition([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 10.0])

    with pytest.raises(RuntimeError, match="reported errors"):
        handler.run_step()

    with pytest.raises(RuntimeError, match="Error reading DWSIM native stream results"):
        handler.get_stream_results()


def test_dwsim_native_molar_flow_read_failure_raises():
    class _BrokenFlowStream:
        def GetAsObject(self):
            return self

        Phases = [SimpleNamespace(Compounds={})]

        def GetMolarFlow(self) -> float:
            raise RuntimeError("read failed")

    class _FakeSim:
        def GetFlowsheetSimulationObject(self, name: str):
            return _BrokenFlowStream()

    handler = DwsimEnhanced(flowsheet_path="non_existent_flowsheet.dwxmz")
    handler.sim = _FakeSim()
    handler.is_fallback = False

    with pytest.raises(RuntimeError, match="Could not read molar flow"):
        handler.get_stream_results()


def test_dwsim_native_dotnet_dictionary_missing_compound_is_zero():
    """Missing compounds in a .NET-style Dictionary (ContainsKey) must return 0, not raise."""

    class _DotNetKeyNotFoundException(Exception):
        """Simulates System.Collections.Generic.KeyNotFoundException (not a KeyError)."""

    class _DotNetDict:
        def __init__(self, data):
            self._data = data

        def ContainsKey(self, key: str) -> bool:
            return key in self._data

        def __getitem__(self, key: str):
            if key not in self._data:
                raise _DotNetKeyNotFoundException(f"Key not found: {key}")
            return self._data[key]

    class _PartialStream:
        def __init__(self, compounds):
            self.Phases = [SimpleNamespace(Compounds=_DotNetDict(compounds))]

        def GetAsObject(self):
            return self

        def GetMolarFlow(self) -> float:
            return 10.0 / 3600.0

    t2_comp = SimpleNamespace(MolarFlow=10.0 / 3600.0, MoleFraction=1.0)
    streams = {
        "WDS": _PartialStream({}),
        "SDST2": _PartialStream({"Tritium": t2_comp}),
        "SDSD2": _PartialStream({}),
    }

    class _FakeSim:
        def GetFlowsheetSimulationObject(self, name: str):
            return streams[name]

    handler = DwsimEnhanced(flowsheet_path="non_existent_flowsheet.dwxmz")
    handler.sim = _FakeSim()
    handler.is_fallback = False
    handler.interop = SimpleNamespace(
        CalculateFlowsheet2=lambda sim: [RuntimeError("flash failed")]
    )

    with pytest.raises(RuntimeError, match="flash failed"):
        handler.run_step()

    res = handler.get_stream_results()
    assert res["WDS"] == [0.0, 0.0, 0.0]
    assert res["SDSD2"] == [0.0, 0.0, 0.0]
    assert res["SDST2"][2] == pytest.approx(2 * 10.0 * handler.M_T)
