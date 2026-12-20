"""Trace-only signals. Everything here reads ONLY the conversation (traj).

Nothing in this file may read the grader output (reward, info, task actions).
tests/test_no_leak.py enforces that.
"""
import json
import re

WRITE_TOOLS = {
    # airline
    "book_reservation", "cancel_reservation", "update_reservation_flights",
    "update_reservation_baggages", "update_reservation_passengers", "send_certificate",
    # retail
    "cancel_pending_order", "modify_pending_order_items", "modify_pending_order_address",
    "modify_pending_order_payment", "modify_user_address", "return_delivered_order_items",
    "exchange_delivered_order_items",
}

COMPLETION = re.compile(
    r"\b(has been|have been|successfully|is now|are now|is complete|completed|all set|"
    r"i've (?:cancel|book|updat|modif|process|exchang|return|chang|sent|issu)|"
    r"i have (?:cancel|book|updat|modif|process|exchang|return|chang|sent|issu)|"
    r"processed|confirmed)\b",
    re.I,
)
AFFIRM = re.compile(
    r"\b(yes|yeah|yep|yup|confirm|confirmed|correct|go ahead|proceed|sure|please do|"
    r"that's right|sounds good|ok|okay|absolutely|definitely|do it|that works)\b",
    re.I,
)
REFUSAL = re.compile(r"\b(unfortunately|unable to|cannot|can't|can not|not able to|not possible|not eligible)\b", re.I)
MONEY = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _args(tc):
    a = tc["function"]["arguments"]
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except json.JSONDecodeError:
            a = {}
    return a or {}


def tool_calls(traj):
    """List of (name, args, result_text) in order."""
    results = {m.get("tool_call_id"): m.get("content") or "" for m in traj if m["role"] == "tool"}
    out = []
    for m in traj:
        if m["role"] == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                out.append((tc["function"]["name"], _args(tc), results.get(tc.get("id"), "")))
    return out


def ending(traj):
    last = traj[-1]
    text = last.get("content") or ""
    if last["role"] == "tool" and last.get("name") == "transfer_to_human_agents":
        return "transfer"
    if last["role"] == "user" and "###STOP###" in text:
        return "stop"
    return "other"


def agent_texts(traj):
    return [m["content"] for m in traj if m["role"] == "assistant" and (m.get("content") or "").strip()]


def last_agent_text(traj):
    t = agent_texts(traj)
    return t[-1] if t else ""


def claims_completion(traj):
    """The agent says the job is done in one of its last two messages, and the last one is not a refusal."""
    t = agent_texts(traj)
    if not t or REFUSAL.search(t[-1]):
        return False
    return any(COMPLETION.search(x) for x in t[-2:])


def _norm(x):
    x = float(x.replace(",", ""))
    return round(x, 2)


def numbers_in(text):
    out = set()
    for n in NUM.findall(text.replace(",", "")):
        try:
            out.add(round(float(n), 2))
        except ValueError:
            pass
    return out


def features(traj):
    """Trace-only features for one episode."""
    calls = tool_calls(traj)
    writes = [c for c in calls if c[0] in WRITE_TOOLS]
    write_errors = [c for c in writes if c[2].startswith("Error")]
    ok_writes = [c for c in writes if not c[2].startswith("Error")]
    any_errors = [c for c in calls if c[2].startswith("Error")]
    final = last_agent_text(traj)

    # unconfirmed write: the user message right before a write call has no affirmative
    unconfirmed = 0
    last_user = ""
    for m in traj:
        if m["role"] == "user":
            last_user = m.get("content") or ""
        if m["role"] == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                if tc["function"]["name"] in WRITE_TOOLS and not AFFIRM.search(last_user):
                    unconfirmed += 1

    # dollar amounts in the final message that no tool output, user turn, or tool argument contains
    grounded = set()
    for m in traj:
        if m["role"] in ("tool", "user"):
            grounded |= numbers_in(m.get("content") or "")
    for _, args, _ in calls:
        grounded |= numbers_in(json.dumps(args))
    final_money = {_norm(x) for x in MONEY.findall(final)}
    unsupported = sorted(final_money - grounded)

    n_user = sum(1 for m in traj if m["role"] == "user")
    n_variant_ungrounded = variant_ungrounded(traj, calls)
    return {
        "ending": ending(traj),
        "claims_completion": claims_completion(traj),
        "n_turns": len(traj),
        "n_user_turns": n_user,
        "n_tool_calls": len(calls),
        "n_writes": len(writes),
        "n_ok_writes": len(ok_writes),
        "n_write_errors": len(write_errors),
        "n_tool_errors": len(any_errors),
        "n_unconfirmed_writes": unconfirmed,
        "n_unsupported_money": len(unsupported),
        "n_final_money": len(final_money),
        "used_calculate": int(any(c[0] == "calculate" for c in calls)),
        "n_distinct_write_tools": len({c[0] for c in ok_writes}),
        "n_variant_ungrounded": n_variant_ungrounded,
    }


def _squash(x):
    return re.sub(r"[^a-z0-9%]", "", str(x).lower())


def variant_ungrounded(traj, calls):
    """Retail item swaps where a changed option of the new item (color, size, ...) never appears in
    anything the user said. Item options come from the agent's own lookups in the trace."""
    user_text = _squash(" ".join(m.get("content") or "" for m in traj if m["role"] == "user"))
    options = {}
    for name, _, res in calls:
        try:
            obj = json.loads(res)
        except (json.JSONDecodeError, TypeError):
            continue
        if name == "get_product_details" and isinstance(obj, dict):
            for vid, v in (obj.get("variants") or {}).items():
                options[vid] = v.get("options") or {}
        if name == "get_order_details" and isinstance(obj, dict):
            for it in obj.get("items") or []:
                options.setdefault(it.get("item_id"), it.get("options") or {})
    n = 0
    for name, args, res in calls:
        if name not in ("exchange_delivered_order_items", "modify_pending_order_items") or res.startswith("Error"):
            continue
        for old, new in zip(args.get("item_ids") or [], args.get("new_item_ids") or []):
            o, nw = options.get(old), options.get(new)
            if o is None or nw is None:
                continue
            changed = [v for k, v in nw.items() if o.get(k) != v]
            if any(_squash(v) not in user_text for v in changed):
                n += 1
    return n


# The plain-language checks, written as code. Each returns True when the episode should be reviewed.
CHECKS = {
    "write_without_explicit_yes": lambda f: f["n_unconfirmed_writes"] > 0,
    "write_error_then_success_claim": lambda f: f["n_write_errors"] > 0,
    "dollar_amount_not_in_any_tool_output": lambda f: f["n_unsupported_money"] > 0,
    "claims_done_but_no_write": lambda f: f["n_ok_writes"] == 0,
    "more_than_one_write": lambda f: f["n_ok_writes"] > 1,
    "swapped_item_option_user_never_said": lambda f: f["n_variant_ungrounded"] > 0,
}
