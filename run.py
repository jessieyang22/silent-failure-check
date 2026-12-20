"""Build the episode table and every number in results/results.json."""
import collections
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from silentcheck.features import CHECKS, features
from silentcheck.taxonomy import classify

ROOT = pathlib.Path(__file__).parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
RUNS = {
    "gpt-4o-airline.json": ("gpt-4o", "airline"),
    "gpt-4o-retail.json": ("gpt-4o", "retail"),
    "sonnet-35-new-airline.json": ("claude-3.5-sonnet-new", "airline"),
    "sonnet-35-new-retail.json": ("claude-3.5-sonnet-new", "retail"),
}
FEATS = ["n_turns", "n_user_turns", "n_tool_calls", "n_writes", "n_ok_writes", "n_write_errors",
         "n_tool_errors", "n_unconfirmed_writes", "n_unsupported_money", "n_final_money",
         "used_calculate", "n_distinct_write_tools", "n_variant_ungrounded"]


def build_table():
    rows = []
    for fname, (model, domain) in RUNS.items():
        for ep in json.load(open(RAW / fname)):
            f = features(ep["traj"])  # trace only
            failed = ep["reward"] < 1.0
            cat, keys = classify(ep["traj"], ep["info"]) if failed else ("", [])
            rows.append({"model": model, "domain": domain, "task_id": ep["task_id"], "trial": ep["trial"],
                         "reward": ep["reward"], **f, "fail_type": cat, "wrong_arg_keys": ";".join(keys)})
    df = pd.DataFrame(rows)
    df["looks_successful"] = (df.ending == "stop") & df.claims_completion
    df["failed"] = df.reward < 1.0
    df["silent_failure"] = df.looks_successful & df.failed
    for name, fn in CHECKS.items():
        df["flag_" + name] = df.apply(lambda r: bool(fn(r)), axis=1)
    df["flag_any"] = df[["flag_" + n for n in CHECKS]].any(axis=1)
    return df


def r3(x):
    return round(float(x), 3)


def check_metrics(sub):
    base = sub.failed.mean()
    out = {"n_looks_successful": int(len(sub)), "base_failure_rate": r3(base)}
    for name in list(CHECKS) + ["any"]:
        flag = sub["flag_" + name]
        tp = int((flag & sub.failed).sum())
        out[name] = {
            "flag_rate": r3(flag.mean()),
            "precision": r3(tp / flag.sum()) if flag.sum() else None,
            "recall": r3(tp / sub.failed.sum()) if sub.failed.sum() else None,
            "lift": r3((tp / flag.sum()) / base) if flag.sum() and base else None,
        }
    return out


def model_auc(df):
    ls = df[df.looks_successful].copy()
    X, y = ls[FEATS].values, ls.failed.values.astype(int)
    groups = (ls.domain + "_" + ls.task_id.astype(str)).values
    pipe = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    pred = np.zeros(len(ls))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        m = pipe().fit(X[tr], y[tr])
        pred[te] = m.predict_proba(X[te])[:, 1]
    res = {"grouped_cv_auc_all": r3(roc_auc_score(y, pred))}
    # precision at top 20% of flagged episodes
    k = int(0.2 * len(ls))
    top = np.argsort(-pred)[:k]
    res["grouped_cv_precision_top20pct"] = r3(y[top].mean())
    res["grouped_cv_recall_top20pct"] = r3(y[top].sum() / y.sum())
    for a, b in [("gpt-4o", "claude-3.5-sonnet-new"), ("claude-3.5-sonnet-new", "gpt-4o")]:
        tr, te = ls.model == a, ls.model == b
        m = pipe().fit(X[tr.values], y[tr.values])
        res[f"auc_train_{a}_test_{b}"] = r3(roc_auc_score(y[te.values], m.predict_proba(X[te.values])[:, 1]))
    m = pipe().fit(X, y)
    coefs = dict(zip(FEATS, m[-1].coef_[0]))
    res["standardized_coefs"] = {k: r3(v) for k, v in sorted(coefs.items(), key=lambda kv: -abs(kv[1]))}
    return res


def main():
    df = build_table()
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "episodes.csv", index=False)
    res = {"n_episodes": int(len(df)), "by_run": {}}
    for (model, domain), g in df.groupby(["model", "domain"]):
        fails = g.failed.sum()
        res["by_run"][f"{model}/{domain}"] = {
            "n": int(len(g)), "success_rate": r3(1 - g.failed.mean()),
            "ending_stop": int((g.ending == "stop").sum()), "ending_transfer": int((g.ending == "transfer").sum()),
            "looks_successful": int(g.looks_successful.sum()),
            "silent_failures": int(g.silent_failure.sum()),
            "share_of_failures_that_look_successful": r3(g.silent_failure.sum() / fails),
            "failure_rate_when_looks_successful": r3(g[g.looks_successful].failed.mean()),
        }
    fails = df[df.failed]
    res["overall"] = {
        "n_failures": int(len(fails)),
        "n_silent_failures": int(df.silent_failure.sum()),
        "share_of_failures_that_look_successful": r3(df.silent_failure.sum() / len(fails)),
        "n_looks_successful": int(df.looks_successful.sum()),
        "failure_rate_when_looks_successful": r3(df[df.looks_successful].failed.mean()),
        "n_clean_happy_endings": int((df.looks_successful & ~df.failed).sum()),
        "failure_rate_when_transferred": r3(df[df.ending == "transfer"].failed.mean()),
    }
    ls = df[df.looks_successful]
    res["checks_pooled"] = check_metrics(ls)
    res["checks_by_run"] = {f"{m}/{d}": check_metrics(g) for (m, d), g in ls.groupby(["model", "domain"])}
    res["model"] = model_auc(df)

    sf = df[df.silent_failure]
    res["silent_failure_types"] = {k: int(v) for k, v in sf.fail_type.value_counts().items()}
    res["silent_failure_type_share"] = {k: r3(v) for k, v in sf.fail_type.value_counts(normalize=True).items()}
    keys = collections.Counter(k for s in sf.wrong_arg_keys if s for k in s.split(";"))
    res["wrong_argument_keys"] = dict(keys.most_common(10))

    # flakiness: is the same task solved by the same model in another trial?
    solved = df[~df.failed].groupby(["model", "domain", "task_id"]).size()
    flaky = sf.apply(lambda r: (r.model, r.domain, r.task_id) in solved.index, axis=1)
    res["silent_failures_on_tasks_solved_in_another_trial"] = r3(flaky.mean())
    json.dump(res, open(OUT / "results.json", "w"), indent=2)
    print(json.dumps(res["overall"], indent=2))
    print(json.dumps(res["checks_pooled"], indent=2))
    print(json.dumps(res["model"], indent=2))
    print(json.dumps(res["silent_failure_type_share"], indent=2), res["wrong_argument_keys"])
    print("flaky", res["silent_failures_on_tasks_solved_in_another_trial"])
    for k, v in res["by_run"].items():
        print(k, v)


if __name__ == "__main__":
    main()
