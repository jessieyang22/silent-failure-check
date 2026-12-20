"""results.json must agree with the per-episode table it came from."""
import json
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).parents[1]
R = json.loads((ROOT / "results" / "results.json").read_text())
DF = pd.read_csv(ROOT / "results" / "episodes.csv")


def test_overall_counts():
    o = R["overall"]
    assert len(DF) == R["n_episodes"] == 1980
    assert int(DF.failed.sum()) == o["n_failures"]
    assert int(DF.silent_failure.sum()) == o["n_silent_failures"]
    assert int(DF.looks_successful.sum()) == o["n_looks_successful"]
    assert o["n_looks_successful"] - o["n_silent_failures"] == o["n_clean_happy_endings"]
    assert round(o["n_silent_failures"] / o["n_failures"], 3) == o["share_of_failures_that_look_successful"]


def test_silent_failure_definition():
    sf = DF[DF.silent_failure]
    assert (sf.ending == "stop").all() and sf.claims_completion.all() and (sf.reward < 1).all()
    assert sum(R["silent_failure_types"].values()) == R["overall"]["n_silent_failures"]


def test_check_precision_recomputes():
    ls = DF[DF.looks_successful]
    for name, m in R["checks_pooled"].items():
        if not isinstance(m, dict):
            continue
        flag = ls["flag_" + name]
        assert round((flag & ls.failed).sum() / flag.sum(), 3) == m["precision"], name
        assert round((flag & ls.failed).sum() / ls.failed.sum(), 3) == m["recall"], name
