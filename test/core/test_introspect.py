"""Unit tests for Modelica model deep introspection engine (introspect.py)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tricys.core.introspect import (
    ModelicaASTParser,
    ModelIntrospection,
    introspect_model,
)

SAMPLE_MODELICA_CODE = """
package TestPlant
  model Reactor
    outer parameter Real time_scale "Time factor";
    parameter Real burn_fraction = 0.05 "Burn fraction";
    Real I[2](start = {10.0, 0.0}) "Tritium inventory";
    Real burn_rate "Burn rate";
  equation
    der(I[1]) = -burn_rate / time_scale;
    der(I[2]) = 0.0;
    burn_rate = burn_fraction * I[1];
  end Reactor;

  model Plant
    inner parameter Real time_scale = 3600 "Global time scale";
    parameter Real TBR = 1.15 "Tritium Breeding Ratio";
    Reactor reactor;
  annotation(
    experiment(startTime = 0, stopTime = 86400, stepSize = 100, tolerance = 1e-6, solver = "dassl")
  );
  end Plant;
end TestPlant;
"""


def test_ast_parser_basic_extraction():
    """Tests basic static AST extraction on a small model snippet."""
    parser = ModelicaASTParser(SAMPLE_MODELICA_CODE, package_path="dummy.mo")
    result: ModelIntrospection = parser.parse_model("TestPlant.Plant")

    assert result.model_name == "TestPlant.Plant"
    assert "time_scale" in result.parameters
    assert result.parameters["time_scale"].default == 3600
    assert result.parameters["time_scale"].is_inner is True

    assert "TBR" in result.parameters
    assert result.parameters["TBR"].default == 1.15

    # Check child subcomponent parameters
    assert "reactor.burn_fraction" in result.parameters
    assert result.parameters["reactor.burn_fraction"].default == 0.05

    # Check subcomponents
    assert "reactor" in result.subcomponents
    assert result.subcomponents["reactor"].type == "Reactor"

    # Check inventories
    inv_names = [inv.name for inv in result.inventories]
    assert "reactor.I" in inv_names
    reactor_inv = next(inv for inv in result.inventories if inv.name == "reactor.I")
    assert reactor_inv.is_state is True
    assert reactor_inv.start == [10.0, 0.0]

    # Check flow rates
    flow_names = [f.name for f in result.flow_rates]
    assert "reactor.burn_rate" in flow_names

    # Check experiment annotation
    assert result.experiment.startTime == 0.0
    assert result.experiment.stopTime == 86400.0
    assert result.experiment.stepSize == 100.0
    assert result.experiment.solver == "dassl"


def test_introspect_model_on_real_example_model():
    """Tests introspection on the real example_model.mo Cycle model."""
    mo_path = Path("tricys/example/example_data/example_model_single/example_model.mo")
    assert mo_path.exists(), "example_model.mo must exist"

    intro = introspect_model(mo_path, "example_model.Cycle")
    assert len(intro.parameters) > 50
    assert len(intro.inventories) >= 15
    assert len(intro.flow_rates) >= 40
    assert len(intro.subcomponents) >= 15

    # Verify key fusion fuel cycle components exist
    assert "sds" in intro.subcomponents
    assert "blanket" in intro.subcomponents
    assert "plasma" in intro.subcomponents
    assert "tes" in intro.subcomponents

    # Verify SDS inventories and TBR parameter
    assert any("blanket.TBR" in p for p in intro.parameters)
    assert any("sds.I" in i.name for i in intro.inventories)

    # Verify JSON serialization
    json_data = intro.to_dict()
    assert json_data["model_name"] == "example_model.Cycle"
    assert isinstance(json_data["parameters"], dict)
    assert isinstance(json_data["inventories"], list)


def test_cli_model_inspect():
    """Tests python -m tricys.main model inspect CLI command."""
    mo_path = "tricys/example/example_data/example_model_single/example_model.mo"
    cmd = [
        sys.executable,
        "-m",
        "tricys.main",
        "model",
        "inspect",
        mo_path,
        "example_model.Cycle",
        "--json",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"CLI inspect failed: {res.stderr}"

    data = json.loads(res.stdout)
    assert data["model_name"] == "example_model.Cycle"
    assert len(data["parameters"]) > 50
    assert len(data["inventories"]) > 10


def test_introspect_extends_and_aux_files_and_categories(tmp_path: Path):
    """Tests extends inheritance resolution, external aux_files loading, and inventory category tagging."""
    aux_mo = tmp_path / "AuxKernel.mo"
    aux_mo.write_text(
        """package AuxKernel
  model BaseISS
    parameter Real T = 6.0 "Residence time";
    parameter Real D_sub = 0.0;
    Real inventory(unit="g", start=0, fixed=true);
    Real inv_D(unit="g", start=0, fixed=true) "Pre-loaded Deuterium inventory";
    Real inv_HTO(unit="g", start=0, fixed=true) "HTO species inventory";
  equation
    der(inventory) = 0.0;
    der(inv_D) = 0.0;
    der(inv_HTO) = 0.0;
  end BaseISS;
end AuxKernel;
""",
        encoding="utf-8",
    )

    main_mo = tmp_path / "MainPlant.mo"
    main_mo.write_text(
        """package MainPlant
  model I_ISS
    extends AuxKernel.BaseISS(T = 4.0);
  end I_ISS;

  model Dust
    Real inv_mobile(unit="g", start=0, fixed=true);
    Real dust_mass(unit="g", start=0, fixed=true) "Cumulative W dust mass";
    Real inv_W_trapped(unit="g", start=0, fixed=true);
    Real cumulative_to_SW(unit="g", start=0, fixed=true);
  equation
    der(inv_mobile) = 0.0;
    der(dust_mass) = 0.0;
    der(inv_W_trapped) = 0.0;
    der(cumulative_to_SW) = 0.0;
  end Dust;

  model Cycle
    parameter Real t_DD_end = 0;
    parameter Real SDS_init = 6100;
    I_ISS i_iss;
    Dust dust;
  end Cycle;

  model Cycle_DD
    extends Cycle(t_DD_end = 2160, SDS_init = 8000);
  end Cycle_DD;
end MainPlant;
""",
        encoding="utf-8",
    )

    intro = introspect_model(main_mo, "MainPlant.Cycle_DD", aux_files=[aux_mo])
    assert "i_iss" in intro.subcomponents
    assert "dust" in intro.subcomponents
    assert intro.parameters["t_DD_end"].default == 2160
    assert intro.parameters["SDS_init"].default == 8000
    assert intro.parameters["i_iss.T"].default == 4.0

    cat_map = {inv.name: inv.category for inv in intro.inventories}
    assert cat_map["i_iss.inventory"] == "tritium_inventory"
    assert cat_map["i_iss.inv_D"] == "deuterium_inventory"
    assert cat_map["i_iss.inv_HTO"] == "diagnostic_substate"
    assert cat_map["dust.dust_mass"] == "non_tritium_mass"
    assert cat_map["dust.inv_W_trapped"] == "diagnostic_substate"
    assert cat_map["dust.cumulative_to_SW"] == "cumulative_accumulator"
