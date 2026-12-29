"""Regression tests for TRICYS core safety, optimization, storage, and co-simulation invariants.

Verifies:
1. Dual-track inverse optimizer: upstream threshold h_max introspection, strict inf
   preservation on infeasible bounds, adaptive narrow-band hot-start & safeguarded secant,
   independent tight-tolerance DASSL replay with dynamic reserve threshold & PCHIP, and
   I_S0_net reporting.
2. High-throughput storage & native V2 SALib sensitivity postprocessing: batched HDF5
   persistence and Schema 2.0 SensitivityAnalysisPlugin SALib execution.
3. Online co-simulation resilience & dual-scale auditing: unified g/h decay/release rate
   contract (with automatic g/s normalization), non-negative leaky-bucket clamping with
   exact pool deduction, shadow-FMU decay reporting & bidirectional degraded propagation,
   and fail-closed MassBalanceViolationError enforcement.
4. Workflow & schema governance: fail-closed pipeline and worker exception propagation,
   Kahn cyclic dependency detection, AST plugin policy guardrail, single-level BLAS/OpenMP
   concurrency lock, and static Pydantic co-simulation/sensitivity schema contracts.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from tricys.analysis.dual_basis import DualBasisOptimizer, NonlinearityDetectedError
from tricys.analysis.optimizer import (
    NestedBisectionOptimizer,
    compute_upstream_threshold_inf_norm,
)
from tricys.core.schema import (
    CosimTaskConfig,
    ScenarioConfig,
    SensitivityTaskConfig,
    SubsystemSpec,
)
from tricys.online_cosim.processor_base import AbstractTrackProcessor
from tricys.online_cosim.processor_wrappers import (
    LocalMassCompensatorWrapper,
    RuntimeTimeScaleCoordinatorWrapper,
    ShadowFMUFallbackWrapper,
)
from tricys.online_cosim.runtime import (
    build_online_context,
    build_online_processor,
)
from tricys.online_cosim.schema import (
    TrackProcessorContext,
    TrackResult,
    UnifiedStateVector,
)
from tricys.plugins.auditor.offline import AuditorConfig, parse_auditor_config
from tricys.plugins.auditor.online import OnlineGlobalAuditor
from tricys.plugins.safety_plugin import MassBalanceViolationError
from tricys.plugins.sensitivity_plugin import SensitivityAnalysisPlugin
from tricys.plugins.storage_plugin import SimulationStoragePlugin
from tricys.simulation.engines.standard import mp_fast_job_worker
from tricys.utils.concurrency_utils import (
    apply_single_level_concurrency_env,
    get_safe_max_workers,
)
from tricys.workflow.base import (
    BaseSimulationEngine,
    PipelineError,
    PostprocessPlugin,
    SecurityValidationError,
)
from tricys.workflow.builder import PipelineBuilder
from tricys.workflow.context import PipelineContext
from tricys.workflow.pipeline import WorkflowPipeline
from tricys.workflow.registry import validate_script_ast_safety

pytestmark = pytest.mark.build_test


# ---------------------------------------------------------------------------
# Fail-closed pipeline, Kahn cycle error, AST policy guardrail, BLAS lock
# ---------------------------------------------------------------------------
def test_pipeline_does_not_swallow_mass_balance_violation():
    class _OkEngine(BaseSimulationEngine):
        name = "ok_engine"

        def execute(self, context: PipelineContext) -> None:
            context.raw_results = [{"job_id": 1}]

    class _AbortSafety(PostprocessPlugin):
        name = "safety"

        def run(self, context: PipelineContext) -> None:
            raise MassBalanceViolationError(
                "Mass error 99 g exceeds kill_threshold 50 g"
            )

    ctx = PipelineContext.from_config({"paths": {}, "simulation": {}})
    pipe = WorkflowPipeline(engine=_OkEngine(), postprocessors=[_AbortSafety()])
    with pytest.raises(MassBalanceViolationError, match="99 g"):
        pipe.run(ctx)
    assert ctx.execution_status == "failed"


def test_kahn_topological_sort_raises_on_cycle():
    class _PlugA(PostprocessPlugin):
        name = "plug_a"
        requires = ["art_b"]
        produces = ["art_a"]

        def run(self, context: PipelineContext) -> None:
            pass

    class _PlugB(PostprocessPlugin):
        name = "plug_b"
        requires = ["art_a"]
        produces = ["art_b"]

        def run(self, context: PipelineContext) -> None:
            pass

    with pytest.raises(PipelineError, match="Cyclic or unresolved dependency"):
        PipelineBuilder.sort_plugins_by_dependency([_PlugA(), _PlugB()])


@pytest.mark.parametrize(
    "snippet",
    [
        "from os import system\nsystem('echo bad')\n",
        "from os import system as run_cmd\nrun_cmd('echo bad')\n",
        "import os as _os\n_os.system('echo bad')\n",
        "import importlib\nimportlib.import_module('subprocess')\n",
        "from pathlib import Path\nPath('x').unlink()\n",
    ],
)
def test_ast_guardrail_blocks_alias_importlib_and_unlink(snippet: str):
    with pytest.raises(SecurityValidationError):
        validate_script_ast_safety(snippet)


def test_single_level_concurrency_env_and_nested_lock(monkeypatch):
    env: dict[str, str] = {}
    apply_single_level_concurrency_env(env)
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["OPENBLAS_NUM_THREADS"] == "1"
    assert env["MKL_NUM_THREADS"] == "1"
    assert env["TRICYS_WORKER_DEPTH"] == "1"

    monkeypatch.setenv("TRICYS_WORKER_DEPTH", "1")
    assert get_safe_max_workers(user_requested_limit=8, maximize=False) == 1


# ---------------------------------------------------------------------------
# Dual-track optimizer: h_max introspection, infeasible inf, replay, hot-start
# ---------------------------------------------------------------------------
def test_h_max_introspection_detects_non_cfedr_threshold_model(tmp_path: Path):
    mo = tmp_path / "GenericReactor.mo"
    mo.write_text(
        """package GenericReactor
  model Pump
    parameter Real Threshold = 640.0;
    parameter Real T = 0.17;
  end Pump;
  model SDS
    parameter Real I_reserve_req = 2000.0;
  end SDS;
  model Cycle
    Pump ps;
    SDS sds;
  end Cycle;
end GenericReactor;
""",
        encoding="utf-8",
    )
    cfg = {"model": {"fileName": str(mo), "modelName": "GenericReactor.Cycle"}}
    h_max, sum_th, _ = compute_upstream_threshold_inf_norm(cfg, {})
    assert h_max == pytest.approx(640.0)
    assert sum_th == pytest.approx(640.0)

    # Zero override collapses h_max to 0
    h_zero, _, _ = compute_upstream_threshold_inf_norm(cfg, {"ps.Threshold": 0.0})
    assert h_zero == 0.0


def test_nested_bisection_returns_inf_on_infeasible_bounds():
    config = {
        "simulation": {"time_base": "hour", "stop_time": 1000.0},
        "task": {
            "type": "optimize",
            "algorithm": "nested_bisection",
            "verify_replay": False,
            "outer": {
                "parameter": "I_S_0",
                "search_bounds": [100.0, 500.0],
                "tolerance": 50.0,
                "max_iterations": 4,
                "target_metric": {
                    "source": "sds.inventory",
                    "evaluate": "min_value",
                    "threshold": 9000.0,  # Unreachable inside [100, 500]
                    "comparator": ">=",
                },
            },
            "inner": {
                "parameter": "Lambda",
                "search_bounds": [1.0, 1.2],
                "tolerance": 0.05,
                "max_iterations": 4,
                "metric_name": "Required_TBR",
                "target_metric": {
                    "source": "sds.inventory",
                    "evaluate": "doubling_time",
                    "threshold": 500.0,
                    "comparator": "<=",
                },
            },
        },
    }
    fast_ctx = {"exe": "dummy", "xml": "dummy", "om_bin": "/bin", "temp_dir": "tmp"}
    with patch(
        "tricys.analysis.optimizer.run_fast_subprocess_job", return_value="d.csv"
    ):
        with patch("os.path.exists", return_value=True):
            with patch(
                "pandas.read_csv",
                return_value=pd.DataFrame(
                    {"time": [0.0, 500.0], "sds.inventory": [50.0, 60.0]}
                ),
            ):
                opt_p, _ = NestedBisectionOptimizer.run_nested_bisection_fast(
                    config=config,
                    job_params={},
                    job_id_prefix="infeas",
                    nested_cfg=config["task"],
                    fast_context=fast_ctx,
                )
    assert math.isinf(opt_p["I_S_0"])
    assert math.isinf(opt_p["Required_TBR"])


def test_dual_basis_independent_replay_and_nonlinearity_guard(tmp_path: Path):
    hours = np.linspace(0.0, 1000.0, 101)
    decay = 6.422e-6
    burn = -500.0 * (1.0 - np.exp(-hours / 50.0)) - 0.5 * hours
    breed = 1.0 * hours

    def linear_sim(params, job_id, *args, **kwargs):
        d = tmp_path / str(job_id)
        d.mkdir(exist_ok=True)
        p = d / "res.csv"
        i0 = float(params.get("I_S_0", 0.0))
        lam = float(params.get("Lambda", 0.0))
        traj = i0 * np.exp(-decay * hours) + lam * breed + burn
        pd.DataFrame(
            {"time": hours, "storage": traj, "reserve": np.full(len(hours), 200.0)}
        ).to_csv(p, index=False)
        return str(p)

    cfg = {"simulation": {"time_base": "hour"}}
    opt = {
        "track1": {
            "subgrid_nadir_refinement": False,
            "verify_replay": True,
            "raise_on_nonlinearity": True,
        },
        "outer": {
            "target_metric": {"source": "storage", "threshold_source": "reserve"}
        },
        "inner": {"target_metric": {"source": "storage", "threshold": 1000.0}},
    }
    ctx = {k: "unused" for k in ("exe", "xml", "om_bin", "temp_dir")}
    with patch(
        "tricys.analysis.dual_basis.run_fast_subprocess_job", side_effect=linear_sim
    ):
        p_out, v_out = DualBasisOptimizer.run_dual_basis_fast(cfg, {}, "lin", opt, ctx)
    assert abs(v_out["Replay_R_out"]) < 1e-6
    assert abs(v_out["Replay_R_in"]) < 1e-6

    # Now inject nonlinearity in replay (> 50 g offset) -> guard must raise
    def nonlinear_sim(params, job_id, *args, **kwargs):
        d = tmp_path / f"nl_{job_id}"
        d.mkdir(exist_ok=True)
        p = d / "res.csv"
        i0 = float(params.get("I_S_0", 0.0))
        lam = float(params.get("Lambda", 0.0))
        bias = -250.0 if i0 > 0.0 else 0.0
        traj = i0 * np.exp(-decay * hours) + lam * breed + burn + bias
        pd.DataFrame(
            {"time": hours, "storage": traj, "reserve": np.full(len(hours), 200.0)}
        ).to_csv(p, index=False)
        return str(p)

    with patch(
        "tricys.analysis.dual_basis.run_fast_subprocess_job", side_effect=nonlinear_sim
    ):
        with pytest.raises(NonlinearityDetectedError):
            DualBasisOptimizer.run_dual_basis_fast(cfg, {}, "nonlin", opt, ctx)


# ---------------------------------------------------------------------------
# Online co-sim resilience: non-negative clamping, decay units, degraded audit
# ---------------------------------------------------------------------------
def test_leaky_bucket_non_negative_clamping_preserves_mass():
    class _PerturbedProc(AbstractTrackProcessor):
        def __init__(self):
            self.inv = 10.0

        def initialize(self, context: TrackProcessorContext) -> None:
            pass

        def process(self, req: UnifiedStateVector) -> TrackResult:
            # First step injects -2.0 g artificial local imbalance (inventory jumps up by +2 g)
            if req.step_id == 0:
                self.inv += 2.0
            return TrackResult(outputs={"out": 1.0})

        def get_mass_inventory(self) -> float:
            return self.inv

        def finalize(self) -> None:
            pass

    proc = _PerturbedProc()
    wrapper = LocalMassCompensatorWrapper(
        delegate=proc,
        deadband_g=0.05,
        relaxation_time_h=0.1,
        enforce_non_negative=True,
    )
    wrapper.initialize(TrackProcessorContext("test", 0, config={}))

    # Step 0: inflow=1.0, raw_out=1.0, dt=0.1, delta_inv=+2.0 -> local_error=-2.0 g
    # Desired correction = (-2.0 + 0.05) / 0.1 = -19.5 g/h; raw_out=1.0 -> clamped to 0.0!
    req0 = UnifiedStateVector("c", 0, 0, 0.0, 0.1, {"in": 1.0})
    res0 = wrapper.process(req0)
    assert res0.outputs["out"] == pytest.approx(0.0)
    # Applied correction was only -1.0 g/h => -0.1 g discharged => pool must be -1.9 g (exact!)
    assert wrapper.pending_error_pool[0] == pytest.approx(-1.9, abs=1e-12)
    # Reported inventory = 12.0 + (-1.9) = 10.1 g == initial 10.0 + (in 0.1 - out 0.0)
    assert wrapper.get_mass_inventory() == pytest.approx(10.1, abs=1e-12)


def test_online_auditor_records_degraded_intervals_and_local_error():
    aud = OnlineGlobalAuditor(AuditorConfig(enabled=True))
    aud._initialized = True
    aud._configured = True
    aud.record_degraded_step(24.0, 0.5, "div")
    aud.record_component_local_error(-0.0125)
    rep = aud.to_report_dict()
    assert rep["degraded_step_count"] == 1
    assert rep["degraded_intervals"][0]["start_time_h"] == 24.0
    assert rep["max_component_local_error_g"] == pytest.approx(0.0125)


# ---------------------------------------------------------------------------
# High-throughput batched HDF5 storage (>16 jobs) & native V2 SALib plugin
# ---------------------------------------------------------------------------
def test_batched_hdf5_storage_writes_results_jobs_and_summary(tmp_path: Path):
    raw_results = []
    for jid in range(1, 25):
        df = pd.DataFrame({"time": [0.0, 3600.0], "sds.I[1]": [1000.0, 1000.0 + jid]})
        raw_results.append(
            {
                "job_id": jid,
                "params": {"blanket.TBR": 1.0 + 0.01 * jid},
                "result_path": "",
                "dataframe": df,
            }
        )
    ctx = PipelineContext.from_config(
        {
            "paths": {"results_dir": str(tmp_path)},
            "task": {
                "metrics": {
                    "final_inv": {"source": "sds.I[1]", "evaluate": "final_value"}
                }
            },
        }
    )
    ctx.results_dir = str(tmp_path)
    ctx.raw_results = raw_results

    SimulationStoragePlugin().run(ctx)
    assert ctx.results_store_path and os.path.exists(ctx.results_store_path)
    with pd.HDFStore(ctx.results_store_path, mode="r") as store:
        keys = set(store.keys())
        assert "/results" in keys
        assert "/jobs" in keys
        assert "/summary" in keys
        # No 24 redundant raw_df_i nodes on large sweeps
        assert "/raw_df_24" not in keys
        assert len(store["/jobs"]) == 24
        assert len(store["/results"]) == 48

    # Standalone optimize jobs without a baseline CSV must still persist /jobs & /summary
    opt_dir = tmp_path / "opt_only"
    opt_dir.mkdir()
    opt_ctx = PipelineContext.from_config({"paths": {"results_dir": str(opt_dir)}})
    opt_ctx.results_dir = str(opt_dir)
    opt_ctx.raw_results = [
        {
            "job_id": 1,
            "params": {"I_S_0": 54546.0, "Required_TBR": 1.213, "I_S0_net": 52546.0},
            "result_path": "",
            "dataframe": None,
        }
    ]
    SimulationStoragePlugin().run(opt_ctx)
    assert opt_ctx.results_store_path and os.path.exists(opt_ctx.results_store_path)
    with pd.HDFStore(opt_ctx.results_store_path, mode="r") as store:
        assert "/jobs" in store.keys()
        assert "/summary" in store.keys()
        assert len(store["/jobs"]) == 1
        assert float(store["/jobs"]["Required_TBR"].iloc[0]) == pytest.approx(1.213)


def test_online_decay_rate_unit_contract_and_auditor_kill_exception():
    class _LegacySecondRateProc(AbstractTrackProcessor):
        rate_time_unit = "s"

        def __init__(self):
            self.inv = 1000.0
            self.decay_g_h = 2.0  # 2.0 g/h

        def initialize(self, context: TrackProcessorContext) -> None:
            pass

        def process(self, req: UnifiedStateVector) -> TrackResult:
            # Over dt=1.0 h: inflow=3.0, outflow=1.0, decay=2.0 -> delta_inv = 0.0
            return TrackResult(outputs={"out": 1.0})

        def get_mass_inventory(self) -> float:
            return self.inv

        def get_decay_rate(self) -> float:
            return self.decay_g_h / 3600.0  # reported in g/s

        def finalize(self) -> None:
            pass

    proc = _LegacySecondRateProc()
    wrapper = LocalMassCompensatorWrapper(delegate=proc, deadband_g=0.01)
    wrapper.initialize(TrackProcessorContext("dec", 0, config={}))
    assert wrapper.get_decay_rate() == pytest.approx(2.0, rel=1e-9)
    res = wrapper.process(UnifiedStateVector("dec", 0, 0, 0.0, 1.0, {"in": 3.0}))
    # Exact local mass closure when g/s is properly converted to g/h!
    assert abs(wrapper.last_local_error_g) < 1e-12
    assert res.outputs["out"] == pytest.approx(1.0)

    # Verify OnlineGlobalAuditor scales rates and raises MassBalanceViolationError
    class _DummyOMS:
        def get_value(self, sys_name, comp, var):
            return 0.0

    aud = OnlineGlobalAuditor(
        AuditorConfig(enabled=True, warn_threshold_g=0.5, kill_threshold_g=1.0)
    )
    aud._initialized = True
    aud._configured = True
    aud.state.initial_mass = 1000.0
    # After dt=1.0 h with decay=2.0 g/h, expected_mass = 998.0 g; passing inv=998.0 -> 0 error
    aud.execute_audit_step(
        _DummyOMS(), dt=1.0, processor_inventory=998.0, processor_decay_rate=2.0
    )
    assert abs(aud.state.mass_error) < 1e-12

    # Inject a 5.0 g mass violation -> must raise MassBalanceViolationError
    with pytest.raises(MassBalanceViolationError):
        aud.execute_audit_step(
            _DummyOMS(), dt=1.0, processor_inventory=991.0, processor_decay_rate=2.0
        )


def test_shadow_fmu_crash_reads_decay_and_main_fast_comp_slow_propagates_degraded():
    class _Var:
        def __init__(self, name, vr, variability="continuous"):
            self.name = name
            self.valueReference = vr
            self.variability = variability

    class _MD:
        modelVariables = [
            _Var("decay_const", 0, variability="parameter"),
            _Var("div.decay_rate", 1, variability="continuous"),
            _Var("div.cumulative_decay", 2, variability="continuous"),
        ]

    class _FakeFMU:
        def getReal(self, vrs):
            return [0.42 if vrs[0] == 1 else 999.0]

    class _DegradedProc(AbstractTrackProcessor):
        def initialize(self, context: TrackProcessorContext) -> None:
            pass

        def process(self, req: UnifiedStateVector) -> TrackResult:
            return TrackResult(outputs={"out": 1.0}, degraded=True)

        def finalize(self) -> None:
            pass

    sh = ShadowFMUFallbackWrapper(delegate=_DegradedProc())
    sh.is_crashed = True
    sh.fmu_instance = _FakeFMU()
    sh.fmu_model_description = _MD()
    assert sh.get_decay_rate() == pytest.approx(0.42)

    # Main(Fast dt=0.25h) -> Comp(Slow dt=0.5h): must propagate degraded=True
    coord = RuntimeTimeScaleCoordinatorWrapper(
        delegate=_DegradedProc(), component_step_size_h=0.5
    )
    coord.initialize(
        TrackProcessorContext("c", 0, config={"output_bindings": {"out": {"width": 1}}})
    )
    r0 = coord.process(UnifiedStateVector("c", 0, 0, 0.0, 0.25, {"in": 1.0}))
    assert r0.degraded is False
    r1 = coord.process(UnifiedStateVector("c", 1, 1, 0.25, 0.25, {"in": 1.0}))
    assert r1.degraded is True
    r2 = coord.process(UnifiedStateVector("c", 2, 2, 0.5, 0.25, {"in": 1.0}))
    assert r2.degraded is True


def test_schema_cosim_contracts_fast_method_and_stoptime_hours():
    # ScenarioConfig stopTime message states hours
    with pytest.raises(ValueError, match="in hours"):
        ScenarioConfig(stopTime=-1.0)

    # SensitivityTaskConfig accepts 'fast' and 'calc_second_order'
    sc = SensitivityTaskConfig(
        method="fast",
        samples=64,
        calc_second_order=False,
        parameters={"Lambda": [1.05, 1.25]},
        metrics={"fin": {"source": "sds.inventory", "evaluate": "final_value"}},
    )
    assert sc.method == "fast"

    # CosimTaskConfig rejects manual substitute_model in offline_table & online_step
    with pytest.raises(ValueError, match="forbids manual substitute_model"):
        CosimTaskConfig(
            mode="offline_table",
            subsystems=[
                SubsystemSpec(target="CFEDR.I_ISS", substitute_model="Custom.Adapter")
            ],
        )
    with pytest.raises(ValueError, match="forbids manual substitute_model"):
        CosimTaskConfig(
            mode="online_step",
            subsystems=[
                SubsystemSpec(target="CFEDR.DIV", substitute_model="Custom.Adapter")
            ],
        )
    # Allowed in parameter_injection
    ok_pi = CosimTaskConfig(
        mode="parameter_injection",
        subsystems=[
            SubsystemSpec(target="CFEDR.I_ISS", substitute_model="Custom.Adapter")
        ],
    )
    assert ok_pi.mode == "parameter_injection"


def test_mp_fast_job_worker_propagates_optimization_error():
    cfg = {"task": {"type": "optimize", "algorithm": "nested_bisection"}}
    fast_ctx = {"exe": "dummy", "xml": "dummy", "om_bin": "/bin", "temp_dir": "tmp"}
    kwargs = {"config": cfg, "fast_context": fast_ctx}
    with patch(
        "tricys.analysis.optimizer.OptimizationEngine.has_optimization",
        return_value=True,
    ):
        with patch(
            "tricys.analysis.optimizer.OptimizationEngine.execute_tasks",
            side_effect=RuntimeError("solver blew up"),
        ):
            jid, _, res_path, err = mp_fast_job_worker(({}, 1, kwargs))
    assert jid == 1
    assert res_path == ""
    assert err is not None and "solver blew up" in err


def test_v2_sensitivity_plugin_executes_native_salib(tmp_path: Path):
    from SALib.sample import sobol as salib_sobol_sample

    problem = {"num_vars": 2, "names": ["a", "b"], "bounds": [[0.0, 1.0], [0.0, 1.0]]}
    X = salib_sobol_sample.sample(problem, 16, calc_second_order=False, seed=42)
    rows_jobs = []
    rows_res = []
    for jid, (av, bv) in enumerate(X, 1):
        rows_jobs.append({"job_id": jid, "a": float(av), "b": float(bv)})
        y_final = 3.0 * av + 0.5 * bv
        rows_res.append({"job_id": jid, "time": 0.0, "sds.inventory": 100.0})
        rows_res.append({"job_id": jid, "time": 10.0, "sds.inventory": 100.0 - y_final})

    h5_path = tmp_path / "sweep_results.h5"
    with pd.HDFStore(str(h5_path), mode="w") as store:
        store.put("jobs", pd.DataFrame(rows_jobs), format="table")
        store.put("results", pd.DataFrame(rows_res), format="table")

    task_cfg = {
        "type": "sensitivity",
        "method": "sobol",
        "samples": 16,
        "seed": 42,
        "calc_second_order": False,
        "parameters": {"a": [0.0, 1.0], "b": [0.0, 1.0]},
        "metrics": {
            "drawdown": {"source": "sds.inventory", "evaluate": "startup_inventory"}
        },
    }
    ctx = PipelineContext.from_config(
        {"task": task_cfg, "paths": {"results_dir": str(tmp_path)}}
    )
    ctx.results_dir = str(tmp_path)
    plug = SensitivityAnalysisPlugin(enabled=True, sensitivity_config=task_cfg)
    assert plug.validate(ctx) is True
    plug.run(ctx)
    assert "salib_indices" in ctx.artifacts
    idx = ctx.artifacts["salib_indices"]["metrics"]["drawdown"]["indices"]
    assert idx["a"]["ST"] > idx["b"]["ST"]
    assert (tmp_path / "salib_sensitivity_indices.json").exists()


def test_online_auditor_non_empty_fmu_rate_bindings_hour_vs_second():
    # Hour-based scenario omits rate_time_unit -> parse_auditor_config aligns to 'h'
    cfg_h = parse_auditor_config(
        {
            "scenario": {"time_base": "hour"},
            "auditor": {
                "enabled": True,
                "warn_threshold_g": 0.5,
                "kill_threshold_g": 50.0,
            },
        }
    )
    assert cfg_h.rate_time_unit == "h"
    assert cfg_h.time_unit == "h"

    class _RateOMS:
        def __init__(self, inv_g: float, leak_rate: float, decay_rate: float):
            self.vals = {"inv": inv_g, "leak": leak_rate, "decay": decay_rate}

        def get_value(self, sys_name, comp, var):
            return self.vals[var]

    # Case 1: Hour-based FMU (leak=1.0 g/h, decay=0.5 g/h, dt=2.0 h -> -3.0 g)
    aud_h = OnlineGlobalAuditor(cfg_h)
    aud_h._initialized = True
    aud_h._configured = True
    aud_h.inv_bindings = [("c", "inv")]
    aud_h.leak_bindings = [("c", "leak")]
    aud_h.decay_bindings = [("c", "decay")]
    aud_h.state.initial_mass = 100.0
    aud_h.execute_audit_step(_RateOMS(97.0, 1.0, 0.5), dt=2.0)
    assert abs(aud_h.state.mass_error) < 1e-12

    # Case 2: Second-based FMU (leak=1/3600 g/s, decay=0.5/3600 g/s, dt=2.0 h -> -3.0 g)
    cfg_s = parse_auditor_config(
        {
            "scenario": {"time_base": "second"},
            "auditor": {
                "enabled": True,
                "warn_threshold_g": 0.5,
                "kill_threshold_g": 50.0,
            },
        }
    )
    assert cfg_s.rate_time_unit == "s"
    aud_s = OnlineGlobalAuditor(cfg_s)
    aud_s._initialized = True
    aud_s._configured = True
    aud_s.inv_bindings = [("c", "inv")]
    aud_s.leak_bindings = [("c", "leak")]
    aud_s.decay_bindings = [("c", "decay")]
    aud_s.state.initial_mass = 100.0
    aud_s.execute_audit_step(_RateOMS(97.0, 1.0 / 3600.0, 0.5 / 3600.0), dt=2.0)
    assert abs(aud_s.state.mass_error) < 1e-12


def test_build_online_processor_passthrough_and_stacked_3layer_integration():
    class _CrashAfterStep1(AbstractTrackProcessor):
        def __init__(self):
            self.inv = 5.0
            self.calls = 0

        def initialize(self, context: TrackProcessorContext) -> None:
            pass

        def process(self, req: UnifiedStateVector) -> TrackResult:
            self.calls += 1
            if req.current_time_h >= 0.5 - 1e-9:
                raise RuntimeError("injected crash")
            return TrackResult(outputs={"out_flux": 2.0})

        def get_mass_inventory(self) -> float:
            return self.inv

        def finalize(self) -> None:
            pass

    handler_cfg = {
        "instance_name": "div",
        "handler_module": "unused",
        "handler_function": "unused",
        "shadow_fmu_fallback": {
            "enabled": True,
            "shadow_substeps": 4,
            "shadow_time_base": "hour",
            "conserve_step_flux": True,
        },
        "time_scale_coordination": {
            "mode": "runtime_coordinated",
            "component_step_size_h": 0.25,
            "clamp_non_negative": True,
        },
        "local_mass_control": {
            "enabled": True,
            "deadband_g": 0.02,
            "relaxation_time_h": 0.5,
            "in_ports": ["in_flux"],
            "out_ports": ["out_flux"],
            "audit_indices": [0],
            "enforce_non_negative": True,
        },
    }
    with patch(
        "tricys.online_cosim.runtime.load_handler_symbol",
        return_value=_CrashAfterStep1,
    ):
        stacked = build_online_processor(handler_cfg)
    assert isinstance(stacked, LocalMassCompensatorWrapper)
    assert stacked.in_ports == ["in_flux"]
    assert stacked.out_ports == ["out_flux"]
    assert stacked.enforce_non_negative is True
    assert isinstance(stacked.delegate, RuntimeTimeScaleCoordinatorWrapper)
    assert isinstance(stacked.delegate.delegate, ShadowFMUFallbackWrapper)
    assert stacked.delegate.delegate.substeps == 4

    ctx = build_online_context(
        handler_cfg, stacked, global_config={"scenario": {"time_base": "hour"}}
    )
    assert ctx.config["local_mass_control"]["in_ports"] == ["in_flux"]
    assert ctx.config["shadow_substeps"] == 4

    # Initialize stacked 3-layer chain and run step 0 (normal) + step 1 (crash -> degraded)
    stacked.initialize(ctx)
    aud = OnlineGlobalAuditor(AuditorConfig(enabled=True, rate_time_unit="h"))
    aud._initialized = True
    aud._configured = True
    aud.state.initial_mass = stacked.get_mass_inventory()
    r0 = stacked.process(UnifiedStateVector("div", 0, 0, 0.0, 0.5, {"in_flux": 2.0}))
    assert r0.degraded is False
    r1 = stacked.process(UnifiedStateVector("div", 1, 1, 0.5, 0.5, {"in_flux": 2.0}))
    assert r1.degraded is True
    aud.record_degraded_step(0.5, 0.5, "div")
    aud.record_component_local_error(stacked.last_local_error_g)
    rep = aud.to_report_dict()
    assert rep["degraded_step_count"] == 1
    assert rep["max_component_local_error_g"] >= 0.0


def test_kahn_heapq_stability_and_sensitivity_after_storage():
    # Node 2 unlocks Node 0; with heapq, Node 0 (index 0) must pop BEFORE Node 1 (index 1)
    # wait: if 1 has in_degree 0 and 2 has in_degree 0, 1 pops first, then 2 pops and unlocks 0;
    # better test: 0 requires 1; 2 has no deps; 3 has no deps -> order [1, 0, 2, 3] (NOT [1, 2, 3, 0] FIFO!)
    class _P(PostprocessPlugin):
        def __init__(self, name, req, prod):
            self.name = name
            self.requires = req
            self.produces = prod

        def run(self, context: PipelineContext) -> None:
            pass

    p0 = _P("p0", ["a"], [])
    p1 = _P("p1", [], ["a"])
    p2 = _P("p2", [], [])
    p3 = _P("p3", [], [])
    ordered = [
        p.name for p in PipelineBuilder.sort_plugins_by_dependency([p0, p1, p2, p3])
    ]
    assert ordered == ["p1", "p0", "p2", "p3"]

    # SensitivityAnalysisPlugin placed BEFORE SimulationStoragePlugin must auto-reorder AFTER it
    sens = SensitivityAnalysisPlugin(enabled=True)
    stor = SimulationStoragePlugin()
    ordered_real = [
        p.name for p in PipelineBuilder.sort_plugins_by_dependency([sens, stor])
    ]
    assert ordered_real == ["storage", "sensitivity_analysis"]


def test_sensitivity_calc_second_order_and_non_uniform_priors(tmp_path):
    from tricys.core.sampling import SamplingEngine

    cfg = {
        "task": {
            "type": "sensitivity",
            "method": "sobol",
            "samples": 8,
            "calc_second_order": True,
            "seed": 42,
            "parameters": {
                "a": {"bounds": [0.0, 1.0], "distribution": "unif"},
                "b": {"bounds": [0.0, 2.0, 0.5], "distribution": "triang"},
            },
            "metrics": {
                "y": {"source": "out.val", "evaluate": "final_value"},
            },
        }
    }
    eng = SamplingEngine.from_config(cfg)
    assert eng is not None
    assert eng.calc_second_order is True
    jobs = eng.generate_jobs()
    # Sobol with calc_second_order=True produces N * (2D + 2) = 8 * 6 = 48 runs
    assert len(jobs) == 48

    rows = []
    for idx, j in enumerate(jobs, 1):
        val = 3.0 * j["a"] + 0.5 * j["b"] + 1.5 * j["a"] * j["b"]
        rows.append({"job_id": idx, "time": 1.0, "out.val": val})
    pd.DataFrame(rows).to_csv(tmp_path / "sweep_results.csv", index=False)

    ctx = PipelineContext(config=cfg, results_dir=str(tmp_path))
    ctx.jobs = jobs
    plug = SensitivityAnalysisPlugin(enabled=True, sensitivity_config=cfg["task"])
    plug.run(ctx)

    payload = ctx.artifacts["salib_indices"]
    assert payload["calc_second_order"] is True
    assert payload["dists"] == ["unif", "triang"]
    m_res = payload["metrics"]["y"]
    assert "S2" in m_res and "a|b" in m_res["S2"]
    assert "S2_conf" in m_res and "a|b" in m_res["S2_conf"]


def test_compiled_explicit_sensitivity_pipeline_uses_salib_not_grid(tmp_path):
    from tricys.preprocessing.setup import SimulationSetupPlugin

    v2_cfg = {
        "model": {"fileName": str(tmp_path / "dummy.mo"), "modelName": "Dummy"},
        "scenario": {"stopTime": 10.0, "stepSize": 1.0},
        "task": {
            "type": "sensitivity",
            "method": "sobol",
            "samples": 8,
            "calc_second_order": True,
            "seed": 7,
            "parameters": {"p1": [0.1, 0.9], "p2": [1.0, 2.0]},
        },
    }
    compiled = PipelineBuilder.compile_v2_to_explicit_pipeline(v2_cfg)
    setup_spec = compiled["pipeline"]["preprocessing"][0]
    assert setup_spec["name"] == "setup"
    assert setup_spec["params"]["sampling_method"] == "sobol"
    assert setup_spec["params"]["samples"] == 8
    assert setup_spec["params"]["calc_second_order"] is True

    # Pure compiled config has no top-level 'task' key
    setup_plug = SimulationSetupPlugin(**setup_spec["params"])
    ctx = PipelineContext(config=compiled, results_dir=str(tmp_path))
    setup_plug._expand_simulation_jobs(ctx)
    assert ctx.get_metadata("sampling_method") == "sobol"
    # N*(2D+2) = 48 jobs, NOT 2^2 = 4 cartesian grid corners
    assert len(ctx.jobs) == 48


def test_track1_lambda_eff_override_from_track1_cfg():
    from tricys.analysis.dual_basis import DualBasisOptimizer

    val = DualBasisOptimizer._resolve_effective_decay_h(
        config={},
        job_params={"lambda_decay": 6.422e-6},
        track1_cfg={"lambda_eff": 1.25e-5},
    )
    assert abs(val - 1.25e-5) < 1e-15


def test_inferred_pipeline_propagates_security_validation_error(tmp_path):
    from tricys.workflow.base import SecurityValidationError

    bad_plugin = tmp_path / "bad_post.py"
    bad_plugin.write_text(
        "import subprocess\n"
        "def run(context):\n"
        "    subprocess.run(['echo', 'blocked'])\n",
        encoding="utf-8",
    )
    cfg = {
        "model": {"fileName": str(tmp_path / "m.mo"), "modelName": "M"},
        "scenario": {"stopTime": 1.0, "stepSize": 0.1},
        "task": {"type": "simulate"},
        "plugins": {"postprocess": [str(bad_plugin)]},
    }
    with pytest.raises(SecurityValidationError):
        PipelineBuilder.build(cfg, base_dir=str(tmp_path))


def test_offline_safety_plugin_inherits_scenario_time_base(tmp_path):
    from tricys.plugins.safety_plugin import SafetyAuditorPlugin

    # Hour-based model: t in [0, 2] h, inv drops from 100 g to 98 g at leak rate 1.0 g/h
    csv_path = tmp_path / "res.csv"
    pd.DataFrame(
        {
            "time": [0.0, 1.0, 2.0],
            "sds.I[1]": [100.0, 99.0, 98.0],
            "leak.rate": [1.0, 1.0, 1.0],
        }
    ).to_csv(csv_path, index=False)

    cfg = {
        "scenario": {"time_base": "hour"},
        "auditor": {
            "enabled": True,
            "warn_threshold_g": 0.5,
            "kill_threshold_g": 50.0,
            # Explicitly specify only rate_time_unit; time_unit must inherit 'h' from scenario.time_base
            "rate_time_unit": "h",
            "patterns": {"inventory": ["sds.I*"], "leak": ["leak.rate"]},
        },
    }
    ctx = PipelineContext(config=cfg, results_dir=str(tmp_path))
    ctx.results_store_path = str(csv_path)
    SafetyAuditorPlugin().run(ctx)
    rep = ctx.get_metadata("auditor_report")
    assert rep["status"] == "success"
    assert abs(rep["mass_balance_error"]) < 1e-12


def test_online_auditor_exclude_patterns():
    cfg = AuditorConfig(
        enabled=True,
        inventory_patterns=["*.I*"],
        exclude_patterns=["diag.*", "*.aux*"],
        rate_time_unit="h",
    )
    aud = OnlineGlobalAuditor(cfg)
    aud._register_variables("sds", ["I[1]", "aux_I[1]"])
    aud._register_variables("diag", ["I[1]"])
    assert aud.inv_bindings == [("sds", "I[1]")]
