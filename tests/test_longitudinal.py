"""LongModel.fit_ind_lme on synthetic data."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from brain_signature.model import LongModel

WAVES = [
    "baseline_year_1_arm_1",
    "2_year_follow_up_y_arm_1",
    "4_year_follow_up_y_arm_1",
]


def _synthetic_long(n=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        base_age = rng.uniform(9, 11)
        sex = str(rng.integers(1, 3))
        u = rng.normal(0, 0.5)
        for k, wave in enumerate(WAVES):
            rows.append(
                {
                    "src_subject_id": f"s{i}",
                    "eventname": wave,
                    "age": base_age + 2 * k,
                    "sex": sex,
                    "mid_motion": rng.uniform(0, 0.3),
                    "diff": 0.1 * k + 0.4 * (base_age - 10) + u + rng.normal(0, 0.3),
                }
            )
    return pd.DataFrame(rows)


def test_ind_lme_adjusts_for_baseline_age():
    model = SimpleNamespace(
        task_name="mid", data={"c": {"ind": _synthetic_long()}}, long_individual_models={}
    )

    LongModel.fit_ind_lme(model, "c")
    fit = model.long_individual_models["c"]

    assert "baseline_age" in fit.fe_params.index
    assert abs(fit.fe_params["baseline_age"] - 0.4) < 0.1
    # Each participant still contributes one row per wave.
    assert fit.nobs == 300 * len(WAVES)


def test_ind_lme_drops_participants_without_a_baseline_visit():
    df = _synthetic_long(n=50)
    df = df[~((df["src_subject_id"] == "s0") & (df["eventname"] == WAVES[0]))]
    model = SimpleNamespace(task_name="mid", data={"c": {"ind": df}}, long_individual_models={})

    LongModel.fit_ind_lme(model, "c")

    assert model.long_individual_models["c"].nobs == 49 * len(WAVES)
