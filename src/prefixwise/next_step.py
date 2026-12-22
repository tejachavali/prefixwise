"""One decision from a report, and a way to check it: "What to change first" and "Compare after fix".

`first_change()` reads the findings (prefixwise.findings) and gives one of four answers: change this first, test
this, no change needed, or not determined. "No change needed" is said only when the report can support it: every
request judged, and at least one that had something to reuse.

`compare()` lays two reports side by side. A report does not record which work it covers, and equal counts do not
prove equal work, so the workload match is always "unknown": it says whether the cause named in the first report
is in the second, never that a fix worked or what it saved.

Both work on what `prefixwise report --json` prints, so a saved report, the terminal and the HTML page get the same
answer. Hashes, counts, ids and Prefixwise's own words only, never prompt text.
"""

from __future__ import annotations

import json
import time

from .fixes import FINDING_ADVICE, FIX_STATUS

CHANGE, TEST, NONE_NEEDED, NOT_DETERMINED = "change", "test", "none_needed", "not_determined"
MATCH_UNKNOWN = "unknown"
OVERHANG = "rebuild_overhang"  # what a test tracks when it is not a cause (_seen)
STILL_PRESENT, NOT_PRESENT = "still_present", "not_present"

# The fix in one plain sentence. The report's list of causes gives the full advice (fixes.FIX_ADVICE).
FIX_PLAIN = {
    "tool_reserialize": "Send the same tools in the same order, written the same way, on every request.",
    "volatile_system": "Keep dates, times and ids out of the system prompt. Put them in the latest user message.",
    "tool_result_mutation": "Send each tool result exactly as it was first sent.",
    "history_edit": "Add new messages at the end. Do not edit earlier ones.",
    "retry_replay": "Check your retry logic: a quick identical retry is billed again in full.",
    "breakpoint_misplaced": "Mark where the unchanging start of the prompt ends (cache_control), so it can be cached.",
    "instructions_uncached": "Move reusable top-level instructions into a developer message at the start of input.",
}
# Misses that no change to the prompt fixes, with where to look instead. Worth raising above no change needed only
# when they are a real part of the traffic.
_OUTSIDE = {
    "evicted": "Give the engine more memory for its cache, or a place to offload it, and rerun.",
    "routing_miss": "Check how requests are routed: the same conversation should reach the same cache.",
}
_OUTSIDE_SHARE = 0.1


class ReportError(ValueError):
    """A file that is not a report `compare` can read, in a sentence for the person who passed it."""


def _count(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 10 ** 15


def _number(v) -> bool:
    """A plain number of a size a report can hold (an integer of 500 digits is not one)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and -1e15 < v < 1e15


def _req(n: int) -> str:
    return f"{n:,} request{'' if n == 1 else 's'}"


def _usd(x) -> str:
    if x is None:
        return "-"
    if 0 < x < 0.00005:
        return "under $0.0001"
    return f"${x:,.2f}" if x >= 1 or x == 0 else f"${x:.4f}"


# -- what to change first -----------------------------------------------------------------

def gaps(f: dict) -> list[str]:
    """What the report cannot tell, a sentence each. Empty when every request in it was judged."""
    s, out = f["summary"], []
    requests = s.get("requests") or 0
    if not requests:
        return ["No request in this report got a verdict."]
    if n := max(f.get("cached_count_missing") or 0, f.get("cache_not_reported") or 0):
        out.append(f"{_req(n)} came back without a cached-token count.")
    if n := f.get("impossible_counts"):
        out.append(f"{_req(n)} reported more cached tokens than the prompt had.")
    if n := f.get("no_usage_requests"):
        out.append(f"{_req(n)} came back without usage.")
    if n := f.get("shed_under_load"):
        out.append(f"{_req(n)} {'was' if n == 1 else 'were'} not judged: the edge was under load.")
    # The `unknown` rows, less those said above (findings._not_judged).
    unknown = sum(u.get("requests") or 0 for u in f.get("unexplained") or [])
    unknown -= (f.get("cache_not_reported") or 0) + (f.get("shed_under_load") or 0)
    if unknown > 0:
        out.append(f"The cause was not determined for {_req(unknown)}.")
    if not f["waste"] and s.get("avoidable_tokens"):
        out.append("The totals count avoidable tokens and no cause is listed for them.")
    # (check._NOT_ELIGIBLE: neither has an earlier turn on its model)
    first = sum(e.get("requests") or 0 for e in f["expected"] if e.get("cause") in ("first_write", "model_switch"))
    if first >= requests:
        out.append("Every request was the first of its conversation on its model, so none had anything to reuse yet.")
    return out


def _changes(f: dict) -> list[dict]:
    """Every avoidable cause, and the finding beside the causes, in one shape."""
    out = []
    for w in f["waste"]:
        # A sum over some of the rows is not the cause's cost: dollars only when each has its own.
        priced = w.get("requests_avoidable") is not None and w["requests_avoidable"] == w.get("requests_avoidable_priced")
        out.append({"cause": w["cause"], "what": w.get("what"), "requests": w.get("requests") or 0,
                    "avoidable_tokens": w["avoidable_tokens"],
                    "avoidable_cost_usd": w.get("avoidable_cost_usd") if priced else None,
                    "fix": FIX_PLAIN.get(w["cause"]) or w.get("fix"), "proxy_fix": w.get("proxy_fix"),
                    "fix_status": w.get("fix_status"), "example": w.get("example")})
    found = f.get("instructions_uncached") or []
    if found:
        priced = all(i.get("priced") == i.get("requests") and i.get("cost_usd") is not None for i in found)
        out.append({"cause": "instructions_uncached",
                    "what": "top-level instructions were billed uncached on every request",
                    "requests": sum(i["requests"] for i in found), "avoidable_tokens": sum(i["tokens"] for i in found),
                    "avoidable_cost_usd": sum(i["cost_usd"] for i in found) if priced else None,
                    "fix": FIX_PLAIN["instructions_uncached"], "proxy_fix": None, "fix_status": None, "example": None})
    return out


def _largest(f: dict) -> dict | None:
    """The avoidable cause that cost most, or None."""
    changes = _changes(f)
    if not changes:
        return None
    by = "cost" if all(c["avoidable_cost_usd"] is not None for c in changes) else "tokens"
    key = (lambda c: (c["avoidable_cost_usd"], c["avoidable_tokens"])) if by == "cost" else \
        (lambda c: c["avoidable_tokens"])
    return {"ranked_by": by, "others": len(changes) - 1, **max(changes, key=key)}


def _seen(f: dict, tracks: list) -> int:
    """How many requests show what a test is about: [cause, detail or None], or the overhang."""
    cause, detail = tracks
    if cause == OVERHANG:
        return sum(1 for c in f.get("history_edits") or [] if c.get("overhang_tokens") and c.get("fix"))
    rows = [r for r in f["waste"] + f["expected"] if r["cause"] == cause]
    if detail is None:
        return sum(r["requests"] for r in rows)
    return sum(d["requests"] for r in rows for d in r.get("details") or [] if d["detail"] == detail)


def _tests(f: dict) -> dict | None:
    """Nothing was wasted, but one thing is worth a test: the first of these that applies. `tracks` is what a
    rerun is checked for."""
    from .findings import DETAIL_FIX, _expiry_note

    for t in f.get("ttl") or []:
        if t.get("pays"):
            return {"cause": "ttl_expired", "tracks": ["ttl_expired", None],
                    "what": f"{_req(t['misses'])} on {t['model']} missed because the 5-minute cache had expired",
                    "fix": f"Test the 1-hour cache (cache_control ttl \"1h\"). It would save at most "
                           f"{_usd(t['saved_at_most_usd'])} and add {_usd(t['extra_write_cost_usd'])} in cache writes."}
    for e in f["expected"]:
        for d in e.get("details") or []:
            if isinstance(d, dict) and d.get("detail") in DETAIL_FIX:
                return {"cause": e["cause"], "tracks": [e["cause"], d["detail"]],
                        "what": f"{_req(d['requests'])}: {d['what']}", "fix": DETAIL_FIX[d["detail"]]}
    over = [c for c in f.get("history_edits") or [] if c.get("overhang_tokens") and c.get("fix")]
    if over:
        return {"cause": over[0]["cause"], "tracks": [OVERHANG, None],
                "what": f"compacting the conversation rewrote unchanged tokens before the change on {_req(len(over))}",
                "fix": FINDING_ADVICE["rebuild_overhang"]["fix"]}
    if _expiry_note(f, f["summary"]):
        return {"cause": "ttl_expired", "tracks": ["ttl_expired", None],
                "what": "the cache expired between turns often enough to be a tenth of the bill or more",
                "fix": "See what the conversations were waiting on (below) and shorten that wait, or keep the cache longer."}
    for e in f["expected"]:
        if e["cause"] in _OUTSIDE and (e.get("requests") or 0) >= _OUTSIDE_SHARE * f["summary"]["requests"]:
            return {"cause": e["cause"], "tracks": [e["cause"], None], "what": f"{_req(e['requests'])}: {e['what']}",
                    "fix": _OUTSIDE[e["cause"]]}
    return None


def first_change(f: dict) -> dict:
    """The one thing to do about this report. `status`:

    - `change`: avoidable waste, its largest cause and the fix for it. By dollars when every avoidable request
      of every cause is priced, else by tokens (`ranked_by`).
    - `not_determined`: no avoidable waste found, and requests the report cannot judge (`gaps`).
    - `test`: nothing wasted, and one thing outside the prompt's own changes that is worth a test.
    - `none_needed`: every request judged, nothing to change.

    `gaps` is given with every status: a change can be worth making while other misses stay unexplained."""
    missing = gaps(f)
    out = {"status": NOT_DETERMINED, "gaps": missing, "requests_failed": f["summary"].get("requests_failed") or 0}
    if largest := _largest(f):
        return {**out, "status": CHANGE, **largest}
    if missing:
        return out
    if test := _tests(f):
        return {**out, "status": TEST, **test}
    return {**out, "status": NONE_NEEDED}


def rerun_steps(first: dict, report: str = "prefixwise report", since: float | None = None, until: float | None = None,
                rerun: str = "Run the same work again, the same way.") -> list[tuple[str, str | None]]:
    """How to check the change on a rerun: (what to do, the command or None). `report` is the command that
    reads this ledger; `since` and `until`, the window of the report being saved, in unix seconds: a duration
    (24h) would name another window by the time the command is run."""
    if first["status"] not in (CHANGE, TEST):
        return []
    from .check import DEFAULT_FAIL_ON

    window = "".join(f" --{k} {v!r}" for k, v in (("since", since), ("until", until)) if v is not None)
    steps = [("Save this report.", f"{report}{window} --json > before.json"),
             # date gives whole seconds, rounded down: a second's wait puts it after every request made so far.
             ("Make the change, then note the time.", "sleep 1; START=$(date +%s)"),
             (rerun, None),
             ("Compare. --since keeps the old misses out of the new report.",
              f'{report} --since "$START" --before before.json')]
    if first["cause"] in DEFAULT_FAIL_ON:
        steps.append(("Once the cause is gone, keep it out with a CI check.", "prefixwise check -- <your agent's tests>"))
    return steps


def evidence_line(first: dict) -> str | None:
    """What stands behind the fix itself, apart from the misses it answers."""
    if first["status"] != CHANGE:
        return None
    if first.get("fix_status") == "proven" and first.get("proxy_fix") in FIX_STATUS:
        return f"{FIX_STATUS[first['proxy_fix']]['plain']} It has not been measured on your work: the rerun does that."
    return "advice that follows from the cause, not a measured result. The rerun shows whether it helps."


def proxy_line(first: dict) -> str | None:
    if not first.get("proxy_fix"):
        return None
    return (f"Prefixwise can make this change for you with --fix {first['proxy_fix']}, on prefixwise serve or "
            "prefixwise run.")


def where_line(first: dict) -> str | None:
    e = first.get("example")
    if not isinstance(e, dict) or not e.get("request_id"):
        return None
    return (f"request {e['request_id']}" + (f" in session {e['session_id']}" if e.get("session_id") else "")
            + (f", changed at {e['first_changed']}" if e.get("first_changed") else ""))


def size_line(first: dict) -> str:
    cost = first.get("avoidable_cost_usd")
    return (f"{_req(first['requests'])}, about {first['avoidable_tokens']:,.0f} avoidable tokens"
            + (f", about {_usd(cost)}" if cost is not None else ", cost not known"))


NONE_NEEDED_TEXT = ("No change needed. Every request was judged and none of the misses was avoidable. "
                    "Keep the prompts and settings as they are.")
SCOPE_TEXT = "This covers prompt caching. It says nothing about waiting time or whether the tasks came out right."


def failed_line(first: dict) -> str | None:
    n = first.get("requests_failed")
    return f"{_req(n)} failed and {'is' if n == 1 else 'are'} not covered by this." if n else None


def render_first(first: dict, steps: list[tuple[str, str | None]] = (), title: str = "What to change first") -> str:
    """The card in the terminal."""
    lines = [title]
    say = lambda text: lines.append(f"  {text}")  # noqa: E731
    if first["status"] == CHANGE:
        say(first["fix"] or "No fix is recorded for this cause: prefixwise report --detail shows the evidence.")
        say(f"Why: {first['what']} ({size_line(first)}).")
        if where := where_line(first):
            say(f"Largest one: {where}.")
        if proxy := proxy_line(first):
            say(proxy)
        say(f"Evidence for the fix: {evidence_line(first)}")
        if first["others"]:
            say(f"{first['others']} more avoidable cause{'' if first['others'] == 1 else 's'} below. Change one at a "
                "time, so the rerun tells you which one helped.")
        if first["gaps"]:
            say("Also not determined: " + " ".join(first["gaps"]))
    elif first["status"] == TEST:
        say("Nothing was wasted. One thing is worth a test:")
        say(f"{first['fix']}")
        say(f"Why: {first['what']}.")
    elif first["status"] == NONE_NEEDED:
        say(NONE_NEEDED_TEXT)
        say(SCOPE_TEXT)
    else:
        say("Not determined. No avoidable waste was found, and this report cannot rule it out:")
        lines += [f"  - {g}" for g in first["gaps"]]
    if failed := failed_line(first):
        say(failed)
    if steps:
        lines += ["", "Compare after fix"]
        for i, (text, command) in enumerate(steps, 1):
            say(f"{i}. {text}")
            if command:
                lines.append(f"     {command}")
    return "\n".join(lines)


# -- compare after fix --------------------------------------------------------------------

_SUMMARY_COUNTS = ("requests", "prompt_tokens", "cached_tokens", "avoidable_tokens", "requests_failed", "requests_priced")
_COVERAGE_COUNTS = ("cache_not_reported", "no_usage_requests", "shed_under_load")


def load_report(path: str) -> dict:
    """The findings of a saved `prefixwise report --json`. ReportError on anything else."""
    make = "Save one with: prefixwise report --json > before.json"
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        raise ReportError(f"cannot read {path}: {exc.strerror or exc}") from None
    if raw.startswith(b"SQLite format 3\x00"):
        raise ReportError(f"{path} is a ledger, not a saved report. Save its report with: "
                          f"prefixwise report --ledger {path} --json > before.json")
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        raise ReportError(f"{path} is not a saved report. {make}") from None
    f = data.get("findings") if isinstance(data, dict) else None
    if problem := _problem(f):
        raise ReportError(f"{path} is not a report this version can compare: {problem}. {make}")
    try:  # the parts only a comparison reads (details, ttl, history edits): one dry run finds any of the wrong shape
        render_compare(compare(f, f))
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError):
        raise ReportError(f"{path} is not a report this version can compare: part of it is malformed. {make}") from None
    return f


def _problem(f) -> str | None:
    """Why these findings cannot vouch for anything, or None. A count that is missing or malformed is refused, not
    read as zero: zero is what "no change needed" and "not in the second report" rest on."""
    if not isinstance(f, dict) or not isinstance(f.get("summary"), dict):
        return "it has no findings"
    s = f["summary"]
    for k in _SUMMARY_COUNTS:
        # An empty ledger sums to null.
        if not (_count(s.get(k)) or (s.get(k) is None and k in s and not s.get("requests"))):
            return f"{k} is missing or malformed"
    requests = s["requests"] or 0
    if (s["cached_tokens"] or 0) > (s["prompt_tokens"] or 0):
        return "it has more cached tokens than prompt tokens"
    if (s["avoidable_tokens"] or 0) > (s["prompt_tokens"] or 0):
        return "it has more avoidable tokens than prompt tokens"
    if (s["requests_priced"] or 0) > requests:
        return "it has more priced requests than requests"
    for k in _COVERAGE_COUNTS:
        if not _count(f.get(k)):
            return f"{k} is missing or malformed"
    for k in ("cached_count_missing", "impossible_counts"):  # (not in a report from before they were counted)
        if k in f and not _count(f[k]):
            return f"{k} is malformed"
    for k in ("cost_usd", "avoidable_cost_usd", "cache_hit_rate"):
        if s.get(k) is not None and not (_number(s[k]) and s[k] >= 0):
            return f"{k} is malformed"
    if s.get("cache_hit_rate") is not None and not (
            s["prompt_tokens"] and abs(s["cache_hit_rate"] - (s["cached_tokens"] or 0) / s["prompt_tokens"]) < 1e-6):
        return "cache_hit_rate does not match its token counts"
    for k in ("waste", "expected", "unexplained"):
        rows = f.get(k)
        if not isinstance(rows, list) or not all(
                isinstance(r, dict) and isinstance(r.get("cause"), str) and isinstance(r.get("what"), str)
                and _count(r.get("requests")) and _count(r.get("avoidable_tokens")) for r in rows):
            return f"{k} is missing or malformed"
        if any(r.get("avoidable_cost_usd") is not None and not _number(r["avoidable_cost_usd"]) for r in rows):
            return f"{k} is malformed"
        if sum(r["requests"] for r in rows) > requests:
            return f"{k} counts more requests than there were"
        for r in rows:
            n, priced = r.get("requests_avoidable"), r.get("requests_avoidable_priced")
            if (n, priced) != (None, None) and not (_count(n) and _count(priced) and priced <= n <= r["requests"]):
                return f"{k} is malformed"
    found = f.get("instructions_uncached", [])
    if not isinstance(found, list) or not all(
            isinstance(r, dict) and _count(r.get("requests")) and _count(r.get("tokens"))
            and (r.get("cost_usd") is None or _number(r["cost_usd"])) for r in found):
        return "instructions_uncached is malformed"
    t = f.get("tasks")
    if t is not None and not (isinstance(t, dict) and all(_count(t.get(k)) for k in (
            "resolved", "successful", "unresolved", "tasks_cut")) and t["successful"] <= t["resolved"]
                              and (t.get("cost_per_successful_usd") is None or _number(t["cost_per_successful_usd"]))):
        return "tasks is malformed"
    c = f.get("covers")
    if c is not None and not (isinstance(c, dict)
                              and all(c.get(k) is None or _number(c[k]) for k in ("first_request_at", "last_request_at"))
                              and all(isinstance(c.get(k), list) and all(isinstance(x, str) for x in c[k])
                                      for k in ("models", "prices_as_of"))):
        return "covers is malformed"
    if c and None not in (c.get("first_request_at"), c.get("last_request_at")) and \
            c["first_request_at"] > c["last_request_at"]:
        return "its last request is before its first"
    return None


def _side(f: dict, label: str) -> dict:
    from .findings import avoidable_priced

    s, t, c = f["summary"], f.get("tasks") or {}, f.get("covers") or {}
    priced = s["requests"] and s["requests_priced"] == s["requests"]
    # A request can be priced and its avoidable part not (a price file with no cache-read rate).
    part = avoidable_priced(f)
    beside = f.get("instructions_uncached") or []
    beside_priced = all(i.get("cost_usd") is not None and i.get("priced") == i["requests"] for i in beside)
    return {"label": label, "first_request_at": c.get("first_request_at"), "last_request_at": c.get("last_request_at"),
            "models": c.get("models"),
            "requests": s["requests"] or 0, "requests_failed": s["requests_failed"] or 0,
            "prompt_tokens": s["prompt_tokens"] or 0,
            # Where some answers carried no count, the share is not known, not lower.
            "cache_hit_rate": s.get("cache_hit_rate") if not (
                f["cache_not_reported"] or f.get("cached_count_missing") or f.get("impossible_counts")) else None,
            "avoidable_tokens": s["avoidable_tokens"] or 0,
            # A total over the priced requests alone would read as a cheaper run.
            "avoidable_cost_usd": s.get("avoidable_cost_usd") if priced and part and part[0] == part[1] else None,
            # Beside the causes and in none of their totals (findings.instructions_uncached).
            "instructions_uncached_tokens": sum(i["tokens"] for i in beside),
            "instructions_uncached_cost_usd": sum(i["cost_usd"] for i in beside) if beside_priced else None,
            "cost_usd": s.get("cost_usd") if priced else None,
            "tasks_resolved": t.get("resolved") or 0, "tasks_successful": t.get("successful") or 0,
            "tasks_unresolved": t.get("unresolved") or 0, "tasks_cut": t.get("tasks_cut") or 0,
            # A task that began before the window cost more than is counted here.
            "cost_per_successful_task_usd": t.get("cost_per_successful_usd") if not t.get("tasks_cut") else None}


def _notes(before: dict, after: dict, a: dict, b: dict) -> list[str]:
    """What makes these two reports harder to compare than two runs of the same work."""
    out = []
    ca, cb = before.get("covers") or {}, after.get("covers") or {}
    a0, a1, b0, b1 = (c.get(k) for c in (ca, cb) for k in ("first_request_at", "last_request_at"))
    if None in (a0, a1, b0, b1):
        out.append("At least one report does not say when its requests were made, so check that the second holds only "
                   "the rerun.")
    elif (a0, a1, a["requests"]) == (b0, b1, b["requests"]):
        out.append("Both reports cover the same number of requests over the same time: they look like one report "
                   "compared with itself.")
    elif b1 < a0:
        out.append("The second report is older than the first.")
    elif b0 <= a1:
        out.append("The reports overlap in time. If they come from one ledger, the second still holds old misses: "
                   "limit it to the rerun, with a --since later than the last request of the first.")
    if a["models"] and b["models"] and set(a["models"]) != set(b["models"]):
        out.append(f"The models differ: {', '.join(a['models'])} before, {', '.join(b['models'])} after.")
    if ca.get("prices_as_of") and cb.get("prices_as_of") and ca["prices_as_of"] != cb["prices_as_of"]:
        out.append("The two were priced from price tables of different dates, so a cost can differ for that alone.")
    if a["cost_usd"] is None or b["cost_usd"] is None:
        out.append("A cost is shown only when every request in the report is priced.")
    elif a["avoidable_cost_usd"] is None or b["avoidable_cost_usd"] is None:
        out.append("An avoidable cost is shown only when the report says every avoidable request has one.")
    if not (a["tasks_resolved"] and b["tasks_resolved"]):
        out.append("Task outcomes are missing. A cheaper run that fails is no saving: record them with "
                   "prefixwise task ID --success (or --failure).")
    for name, x in (("first", a), ("second", b)):
        if n := x["tasks_cut"]:
            out.append(f"The {name} report leaves out part of {n:,} task{'' if n == 1 else 's'}, whose other requests are "
                       "outside its time window, so its cost per successful task is not shown.")
        if n := x["tasks_unresolved"]:
            out.append(f"The {name} report has {n:,} task{'' if n == 1 else 's'} with no outcome yet, in none of its "
                       "task figures.")
    out.append("Neither report records deadlines, so cost per correct task done on time is not shown.")
    return out


def compare(before: dict, after: dict, before_label: str = "before", after_label: str = "after") -> dict:
    """Two reports' findings side by side. `first.result` says whether the cause to change first in `before` is in
    `after`: `still_present`, `not_present`, or `not_determined` when `after` cannot rule it out."""
    a, b = _side(before, before_label), _side(after, after_label)
    was, now = first_change(before), first_change(after)
    left = {c["cause"]: c for c in _changes(after)}
    target = None
    if was["status"] == TEST:
        n = _seen(after, was["tracks"])
        result = STILL_PRESENT if n else NOT_DETERMINED if now["gaps"] else NOT_PRESENT
        target = {"kind": TEST, "cause": was["cause"], "what": was["what"], "fix": was["fix"], "result": result,
                  "before": {"requests": _seen(before, was["tracks"])},
                  "after": {"requests": n} if result != NOT_DETERMINED else None}
    elif was["status"] == CHANGE:
        found = left.get(was["cause"])
        result = STILL_PRESENT if found else NOT_DETERMINED if now["gaps"] else NOT_PRESENT
        target = {"kind": CHANGE, "cause": was["cause"], "what": was["what"], "fix": was["fix"], "result": result,
                  "before": {k: was[k] for k in ("requests", "avoidable_tokens", "avoidable_cost_usd")},
                  "after": ({k: found[k] for k in ("requests", "avoidable_tokens", "avoidable_cost_usd")} if found else
                            {"requests": 0, "avoidable_tokens": 0, "avoidable_cost_usd": 0.0})
                  if result != NOT_DETERMINED else None}
    seen = {c["cause"] for c in _changes(before)}
    return {"workload_match": {"status": MATCH_UNKNOWN,
                               "why": "A report does not record which work it covers, and equal counts do not prove "
                                      "equal work."},
            "before": a, "after": b, "first": target,
            "new_causes": [{k: c[k] for k in ("cause", "what", "requests", "avoidable_tokens", "avoidable_cost_usd")}
                           for c in left.values() if c["cause"] not in seen],
            "next": now, "notes": _notes(before, after, a, b)}


def _when(side: dict) -> str:
    a, b = side["first_request_at"], side["last_request_at"]
    if a is None or b is None:
        return "times not recorded"
    try:
        day = lambda t: time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(t))  # noqa: E731
        return f"{day(a)} to {day(b)} UTC"
    except (OverflowError, ValueError, OSError):
        return "times not readable"


def compare_rows(c: dict) -> list[tuple[str, str, str]]:
    from .findings import share_pct

    a, b = c["before"], c["after"]
    pct = lambda x: "-" if x is None else share_pct(x, 1)  # noqa: E731
    rows = [("requests", *(f"{x['requests']:,}" for x in (a, b))),
            ("prompt tokens", *(f"{x['prompt_tokens']:,}" for x in (a, b))),
            ("read from cache", *(pct(x["cache_hit_rate"]) for x in (a, b))),
            ("avoidable tokens", *(f"{x['avoidable_tokens']:,}" for x in (a, b))),
            ("avoidable cost (estimate)", *(_usd(x["avoidable_cost_usd"]) for x in (a, b)))]
    if a["instructions_uncached_tokens"] or b["instructions_uncached_tokens"]:
        rows += [("also avoidable: uncached instructions, tokens (estimate)",
                  *(f"{x['instructions_uncached_tokens']:,}" for x in (a, b))),
                 ("also avoidable: uncached instructions, cost (estimate)",
                  *(_usd(x["instructions_uncached_cost_usd"]) for x in (a, b)))]
    rows.append(("cost (estimate)", *(_usd(x["cost_usd"]) for x in (a, b))))
    if a["requests_failed"] or b["requests_failed"]:
        rows.append(("failed requests", *(f"{x['requests_failed']:,}" for x in (a, b))))
    if a["tasks_resolved"] or b["tasks_resolved"]:
        rows += [("tasks that succeeded", *(f"{x['tasks_successful']:,} of {x['tasks_resolved']:,}"
                                            if x["tasks_resolved"] else "-" for x in (a, b))),
                 ("cost per successful task", *(_usd(x["cost_per_successful_task_usd"]) for x in (a, b)))]
    return rows


def result_lines(c: dict) -> list[str]:
    """What the second report says about the cause the first one named."""
    t = c["first"]
    if t is None:
        return ["The first report named nothing to change, so there is no fix to check."]
    size = lambda x: _req(x["requests"]) + (f", {x['avoidable_tokens']:,.0f} avoidable tokens"  # noqa: E731
                                            if t["kind"] == CHANGE else "")
    if t["result"] == STILL_PRESENT:
        return [f"Still there: {t['what']}.", f"Before: {size(t['before'])}. After: {size(t['after'])}."]
    if t["result"] == NOT_DETERMINED:
        return [f"Not determined: {t['what']}.",
                "The second report does not show it, and cannot rule it out. " + " ".join(c["next"]["gaps"])]
    return [f"Not in the second report: {t['what']}.", f"Before: {size(t['before'])}. After: none.",
            "That is what a working fix looks like if both runs did the same work. These reports cannot show that "
            "they did."]


def render_compare(c: dict) -> str:
    """The comparison in the terminal."""
    a, b = c["before"], c["after"]
    rows = [("", "before", "after"), *compare_rows(c)]
    width = [max(len(r[i]) for r in rows) for i in range(3)]
    lines = ["Compare after fix", f"  before: {a['label']} ({_when(a)})", f"  after:  {b['label']} ({_when(b)})", "",
             f"Workload match: unknown. {c['workload_match']['why']} Read these as two reports side by side.", ""]
    lines += [f"  {r[0]:<{width[0]}}  {r[1]:>{width[1]}}  {r[2]:>{width[2]}}" for r in rows]
    lines += ["", *result_lines(c)]
    for n in c["new_causes"]:
        lines.append(f"New in the second report: {n['what']} ({_req(n['requests'])}, "
                     f"{n['avoidable_tokens']:,.0f} avoidable tokens).")
    lines += ["", "Before you rely on this", *(f"  - {n}" for n in c["notes"])]
    lines += ["", render_first(c["next"], title="What to change next")]
    return "\n".join(lines)
