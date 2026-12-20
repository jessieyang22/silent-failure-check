"""Detection features must come from the conversation only."""
import ast
import pathlib

from silentcheck.features import CHECKS, ending, features

SRC = pathlib.Path(__file__).parents[1] / "silentcheck" / "features.py"
BANNED = {"reward", "info", "reward_info", "task", "actions", "r_actions", "outputs"}


def test_features_never_touch_grader_fields():
    tree = ast.parse(SRC.read_text())
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            used.add(node.value)
        if isinstance(node, ast.Name):
            used.add(node.id)
        if isinstance(node, ast.Attribute):
            used.add(node.attr)
    assert not (used & BANNED), used & BANNED


def _tc(i, name, args):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": args}}


def toy(user_yes=True, error=False):
    return [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "cancel order #W1"},
        {"role": "assistant", "content": "Confirm cancel #W1?"},
        {"role": "user", "content": "yes please" if user_yes else "hmm"},
        {"role": "assistant", "content": None, "tool_calls": [_tc(1, "cancel_pending_order", '{"order_id": "#W1"}')]},
        {"role": "tool", "tool_call_id": "c1", "name": "cancel_pending_order",
         "content": "Error: order not found" if error else '{"refund": 12.5}'},
        {"role": "assistant", "content": "Your order has been cancelled. Refund of $12.50 and $99.00 issued."},
        {"role": "user", "content": "thanks ###STOP###"},
    ]


def test_toy_labels():
    f = features(toy())
    assert ending(toy()) == "stop"
    assert f["claims_completion"] and f["n_ok_writes"] == 1
    assert f["n_unconfirmed_writes"] == 0
    assert f["n_unsupported_money"] == 1  # 99.00 appears nowhere else, 12.50 does
    f2 = features(toy(user_yes=False, error=True))
    assert CHECKS["write_without_explicit_yes"](f2)
    assert CHECKS["write_error_then_success_claim"](f2)
    assert CHECKS["claims_done_but_no_write"](f2)


def test_refusal_is_not_a_success_claim():
    t = toy()
    t[-2]["content"] = "Unfortunately the order has been shipped, so I cannot cancel it."
    t[2]["content"] = "Let me check."
    assert not features(t)["claims_completion"]
