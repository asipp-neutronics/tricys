"""Time-base equivalence for the analytical initial-inventory decay response."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from tricys.analysis.dual_basis import DualBasisOptimizer


@pytest.mark.parametrize("decay", [6.422e-6, 1.0e-5])
def test_dual_basis_uses_hourly_decay_for_both_time_bases(tmp_path, decay):
    hours = np.linspace(0, 43830, 301)
    # Linear forced system with an early startup deficit and positive breeding.
    burn = -1000 * (1 - np.exp(-hours / 100)) - hours
    breed = hours.copy()
    outputs = []
    for time_base, factor in [("hour", 1), ("second", 3600)]:

        def simulate(params, job_id, *args, **kwargs):
            folder = tmp_path / str(job_id)
            folder.mkdir(exist_ok=True)
            path = folder / "result.csv"
            pd.DataFrame(
                {
                    "time": hours * factor,
                    "storage": burn + params["Lambda"] * breed,
                    "reserve": np.full(len(hours), 100.0),
                }
            ).to_csv(path, index=False)
            return str(path)

        config = {"simulation": {"time_base": time_base}}
        opt = {
            "track1": {"subgrid_nadir_refinement": False},
            "outer": {
                "target_metric": {"source": "storage", "threshold_source": "reserve"}
            },
            "inner": {"target_metric": {"source": "storage", "threshold": 43830.0}},
        }
        context = {k: "unused" for k in ("exe", "xml", "om_bin", "temp_dir")}
        params = {} if decay == 6.422e-6 else {"lambda_decay": decay}
        with patch(
            "tricys.analysis.dual_basis.run_fast_subprocess_job", side_effect=simulate
        ):
            values, _ = DualBasisOptimizer.run_dual_basis_fast(
                config, params, time_base, opt, context
            )
        initial, tbr = values["I_S_0"], values["Required_TBR"]
        trajectory = initial * np.exp(-decay * hours) + tbr * breed + burn
        assert trajectory[-1] == pytest.approx(2 * initial, abs=1e-8)
        assert trajectory[1:].min() == pytest.approx(100.0, abs=1e-8)
        outputs.append(values)
    assert outputs[0] == pytest.approx(outputs[1], abs=1e-8)
