"""Explains WHY a failed episode failed by diffing against the grader's reference actions.

This module reads ground truth (info). It is used only to explain failures, never to detect them.
"""
import collections
import json

from .features import WRITE_TOOLS, tool_calls


def _canon(x):
    return json.dumps(x, sort_keys=True)


def classify(traj, info):
    gt = [a for a in info["task"]["actions"] if a["name"] in WRITE_TOOLS]
    done = [(n, a) for n, a, r in tool_calls(traj) if n in WRITE_TOOLS and not r.startswith("Error")]
    r_info = (info.get("reward_info") or {}).get("info") or {}
    diff_keys = []
    if r_info.get("r_actions") == 1.0:
        return "right_database_state_but_missing_info_in_reply", diff_keys
    if not gt and done:
        return "took_an_action_none_was_due", diff_keys
    if gt and not done:
        return "no_action_taken", diff_keys
    gt_names = collections.Counter(a["name"] for a in gt)
    done_names = collections.Counter(n for n, _ in done)
    if gt_names == done_names:
        by_name = collections.defaultdict(list)
        for n, a in done:
            by_name[n].append(a)
        for a in gt:
            mine = by_name[a["name"]].pop(0)
            for k in set(a["kwargs"]) | set(mine):
                if _canon(a["kwargs"].get(k)) != _canon(mine.get(k)):
                    diff_keys.append(k)
        if diff_keys:
            return "right_action_wrong_arguments", sorted(set(diff_keys))
        return "same_calls_but_state_differs", diff_keys
    if sum(done_names.values()) > sum(gt_names.values()):
        return "extra_or_wrong_action", diff_keys
    return "missing_or_wrong_action", diff_keys
