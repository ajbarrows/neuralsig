"""Within-person correlation of task performance with signature scores (synthetic)."""

import numpy as np
import pandas as pd

from brain_signature.subtypes import within_person_correlation


def _visits(n=200, waves=4, seed=0):
    """Between people, performance and score rise together; within a person, they oppose."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        level = rng.normal(0, 3)
        for _ in range(waves):
            dev = rng.normal()
            rows.append(
                {
                    "src_subject_id": f"s{i}",
                    "perf": level + dev,
                    "diff": level - 0.5 * dev + rng.normal(0, 0.5),
                }
            )
    return pd.DataFrame(rows)


def test_within_person_ignores_differences_between_people():
    df = _visits()
    overall = np.corrcoef(df["perf"], df["diff"])[0, 1]
    within = within_person_correlation(df, "perf", "diff")

    assert overall > 0.8  # pooled correlation is dominated by between-person levels
    assert within["r"] < -0.5  # within a person, better performance, lower score
    assert within["df"] == 800 - 200 - 1
    assert within["p"] < 1e-10


def test_matches_correlation_of_person_centered_values():
    df = _visits(n=50, seed=1)
    centered = df.groupby("src_subject_id")[["perf", "diff"]].transform(lambda c: c - c.mean())
    expected = np.corrcoef(centered["perf"], centered["diff"])[0, 1]

    assert np.isclose(within_person_correlation(df, "perf", "diff")["r"], expected)
    assert np.isclose(within_person_correlation(df, "perf", "diff", sign=-1)["r"], -expected)


def test_participants_with_one_visit_are_left_out():
    df = _visits(n=20, seed=2)
    single = pd.DataFrame({"src_subject_id": ["lone"], "perf": [100.0], "diff": [-100.0]})
    res = within_person_correlation(pd.concat([df, single]), "perf", "diff")
    assert res["n_subjects"] == 20 and res["n_obs"] == 80


def test_derived_phenotype_is_a_minus_b_and_skips_missing_inputs(capsys):
    from brain_signature.subtypes import add_derived_phenotypes

    df = pd.DataFrame({"reward": [300.0, 280.0], "neutral": [320.0, 270.0]})
    out = add_derived_phenotypes(
        df, {"speedup": ["reward", "neutral"], "other": ["reward", "absent"]}
    )
    assert out["speedup"].tolist() == [-20.0, 10.0]
    assert "other" not in out and "cannot derive other" in capsys.readouterr().out
