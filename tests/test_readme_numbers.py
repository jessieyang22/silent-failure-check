"""Fails if any number in the README Results section is not backed by results.json."""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).parents[1]
R = json.loads((ROOT / "results" / "results.json").read_text())
README = (ROOT / "README.md").read_text()


def leaves(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from leaves(v)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield x


def allowed():
    out = set()
    for v in leaves(R):
        out.add(str(v))
        if isinstance(v, float):
            out.add(f"{v * 100:.1f}%")
            out.add(f"{v:.3f}")
            out.add(f"{v:g}")
        else:
            out.add(f"{v:,}")
    return out


def results_section():
    return README.split("## Results", 1)[1].split("\n## ", 1)[0]


def test_every_results_number_is_in_results_json():
    ok = allowed()
    sec = results_section()
    sec = re.sub(r"`[^`]*`", "", sec)  # file names
    sec = re.sub(r"Claude 3\.5 Sonnet|GPT-4o|tau-bench", "", sec)
    bad = [n for n in re.findall(r"\d[\d,]*(?:\.\d+)?%?", sec) if n not in ok]
    assert not bad, f"README numbers not in results.json: {bad}"


def test_headline_numbers():
    o = R["overall"]
    head = README.split("## Results", 1)[1]
    for s in [f"{R['n_episodes']:,}", str(o["n_failures"]), str(o["n_silent_failures"]),
              f"{o['share_of_failures_that_look_successful'] * 100:.1f}%",
              f"{R['model']['grouped_cv_auc_all']}", str(o["n_clean_happy_endings"])]:
        assert s in README, s
    assert f"{o['n_silent_failures']} silent failures" in README
    assert f"{R['n_episodes']:,} conversations" in head
