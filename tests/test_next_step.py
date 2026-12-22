"""What to change first, and Compare after fix (prefixwise.next_step): one decision from a report, and a check on a
rerun that never claims more than two reports can show."""

import copy
import json

import pytest

from prefixwise.cli import main
from prefixwise.findings import findings
from prefixwise.html_report import render as render_html
from prefixwise.ledger import Ledger, LedgerEntry
from prefixwise.next_step import (CHANGE, NONE_NEEDED, NOT_DETERMINED, NOT_PRESENT, STILL_PRESENT, TEST, ReportError,
                                  compare, first_change, load_report, render_compare, render_first, rerun_steps)


def _row(cause, avoidable=0, cost=0.0, at=1000.0, prompt=2000, cached=None, legit=None, **kw):
    base = dict(session_id="s", agent_id="a", provider="anthropic", model="claude-haiku-5-5", cause=cause,
                prompt_tokens=prompt, cached_tokens=prompt if cached is None and cause == "none" else cached or 0,
                avoidable_tokens=avoidable, avoidable_cost=cost, cost=0.001, legit=legit, request_id=f"r-{cause}-{at}",
                price_as_of="2026-12-14")
    return LedgerEntry(**{**base, **kw}), at


def _ledger(path, rows):
    led = Ledger(str(path))
    for entry, at in rows:
        led.record(entry, at=at)
    return led


HEALTHY = [_row("first_write", at=1.0), _row("none", at=2.0), _row("none", at=3.0)]


def _found(tmp_path, rows, name="l.db"):
    return findings(_ledger(tmp_path / name, rows))


# -- what to change first -----------------------------------------------------------------

def test_a_healthy_report_needs_no_change(tmp_path):
    first = _found(tmp_path, HEALTHY)["first"]
    assert first["status"] == NONE_NEEDED and first["gaps"] == []
    assert rerun_steps(first) == []
    text = render_first(first)
    assert "No change needed." in text and "says nothing about waiting time" in text


def test_the_costliest_cause_comes_first_with_its_request_and_fix(tmp_path):
    f = _found(tmp_path, HEALTHY + [
        _row("history_edit", 9000, 0.001, at=4.0, legit=False),  # more tokens, on a cheaper model
        _row("tool_reserialize", 1000, 0.004, at=5.0, legit=False, divergence_role="tools", divergence_index=0),
        _row("tool_reserialize", 1500, 0.006, at=6.0, legit=False, divergence_role="tools", divergence_index=2)])
    first = f["first"]
    assert (first["status"], first["cause"], first["ranked_by"], first["others"]) == (CHANGE, "tool_reserialize", "cost", 1)
    assert first["example"] == {"request_id": "r-tool_reserialize-6.0", "session_id": "s", "first_changed": "tools[2]"}
    text = render_first(first, rerun_steps(first))
    assert "same order" in text and "--fix canonical_tools" in text and "passed a replay" in text
    assert "has not been measured on your work" in text
    assert "prefixwise check" in text


def test_without_every_price_the_order_is_by_tokens_and_no_partial_dollars(tmp_path):
    first = _found(tmp_path, HEALTHY + [
        _row("tool_reserialize", 1000, 0.9, at=4.0, legit=False),
        _row("history_edit", 4000, 0.001, at=5.0, legit=False),
        _row("history_edit", 4000, None, at=6.0, legit=False)])["first"]
    assert (first["cause"], first["ranked_by"], first["avoidable_cost_usd"]) == ("history_edit", "tokens", None)
    text = render_first(first, rerun_steps(first))
    assert "cost not known" in text and "advice that follows from the cause" in text
    assert "prefixwise check" not in text  # the CI check does not fail on this cause by default


@pytest.mark.parametrize("row", [
    _row("unknown", at=9.0, evidence="no idea"),
    _row("unknown", at=9.0, detail="shed_under_load"),
    _row("unknown", at=9.0, prompt=0, evidence="x"),
])
def test_a_request_that_was_not_judged_withholds_no_change_needed(tmp_path, row):
    first = _found(tmp_path, HEALTHY + [row])["first"]
    assert first["status"] == NOT_DETERMINED and first["gaps"]
    assert "No change needed" not in render_first(first)


def test_a_server_without_cached_counts_is_not_healthy(tmp_path):
    from prefixwise.classifier import CACHE_NOT_REPORTED
    first = _found(tmp_path, HEALTHY + [_row("unknown", at=9.0, evidence=CACHE_NOT_REPORTED)])["first"]
    assert first["status"] == NOT_DETERMINED and "cached-token count" in " ".join(first["gaps"])
    assert "cause was not determined" not in " ".join(first["gaps"])  # said once, not twice


def test_nothing_but_first_requests_shows_nothing(tmp_path):
    first = _found(tmp_path, [_row("first_write", at=1.0), _row("first_write", at=2.0, session_id="t")])["first"]
    assert first["status"] == NOT_DETERMINED and "first of its conversation" in first["gaps"][0]


def test_an_empty_ledger_is_not_healthy(tmp_path):
    assert findings(Ledger(str(tmp_path / "e.db")))["first"]["status"] == NOT_DETERMINED


def test_a_change_still_says_what_is_not_determined(tmp_path):
    first = _found(tmp_path, HEALTHY + [_row("tool_reserialize", 10, 0.1, at=4.0, legit=False),
                                        _row("unknown", at=9.0, evidence="no idea")])["first"]
    assert first["status"] == CHANGE and "Also not determined" in render_first(first)


def test_a_fix_beside_the_causes_is_never_no_change_needed(tmp_path):
    row = _row("none", at=4.0, instructions_uncached_tokens=700, instructions_uncached_cost=0.01)
    first = _found(tmp_path, HEALTHY + [row])["first"]
    assert (first["status"], first["cause"], first["avoidable_tokens"]) == (CHANGE, "instructions_uncached", 700)


def test_an_expected_miss_with_something_to_try_is_a_test(tmp_path):
    f = _found(tmp_path, HEALTHY + [_row("first_write", at=4.0, detail="volatile_prefix_at_start", legit=True)])
    assert f["first"]["status"] == TEST
    text = render_first(f["first"], rerun_steps(f["first"]))
    assert "worth a test" in text and "No change needed" not in text and "Compare after fix" in text


def test_evictions_count_only_as_a_real_part_of_the_traffic(tmp_path):
    many = HEALTHY + [_row("evicted", at=4.0)]
    assert _found(tmp_path, many)["first"]["cause"] == "evicted"
    few = [_row("none", at=float(i)) for i in range(2, 40)] + [_row("evicted", at=50.0)]
    assert _found(tmp_path, few, "few.db")["first"]["status"] == NONE_NEEDED


def test_failed_requests_are_said_not_to_be_covered(tmp_path):
    failed = _row("unknown", at=4.0, prompt=0, status=500, error="http_500", cost=None)
    first = _found(tmp_path, HEALTHY + [failed])["first"]
    assert first["status"] == NONE_NEEDED and "1 request failed and is not covered" in render_first(first)


# -- compare after fix --------------------------------------------------------------------

BROKEN = HEALTHY + [_row("tool_reserialize", 2000, 0.002, at=4.0, legit=False)]


def _later(rows, by=100.0):
    return [(copy.copy(e), at + by) for e, at in rows]


def test_equal_totals_never_make_a_working_fix(tmp_path):
    """Two unrelated workloads can have the same counts: no claim that the fix worked, none of savings."""
    before = _found(tmp_path, BROKEN)
    other = _later([*HEALTHY, _row("none", at=4.0, session_id="another")])
    after = _found(tmp_path, other, "after.db")
    assert before["summary"]["requests"] == after["summary"]["requests"]
    assert before["summary"]["prompt_tokens"] == after["summary"]["prompt_tokens"]
    c = compare(before, after)
    assert c["workload_match"]["status"] == "unknown" and c["first"]["result"] == NOT_PRESENT
    text = render_compare(c)
    assert "Workload match: unknown" in text and "if both runs did the same work" in text
    for claim in ("saved", "saving of", "fixed", "verified", "worked"):
        assert claim not in text.lower()
    assert "%  " not in text.split("cost (estimate)")[1].split("\n")[0]  # no change column to read as a saving


def test_a_cause_that_is_still_there_says_so(tmp_path):
    c = compare(_found(tmp_path, BROKEN), _found(tmp_path, _later(BROKEN), "after.db"))
    assert c["first"]["result"] == STILL_PRESENT and "Still there" in render_compare(c)


def test_a_rerun_that_cannot_rule_the_cause_out_is_not_determined(tmp_path):
    after = _found(tmp_path, _later(HEALTHY + [_row("unknown", at=9.0, evidence="no idea")]), "after.db")
    c = compare(_found(tmp_path, BROKEN), after)
    assert c["first"]["result"] == NOT_DETERMINED and c["first"]["after"] is None
    assert "cannot rule it out" in render_compare(c) and "working fix" not in render_compare(c)


def test_an_empty_rerun_is_not_a_fix(tmp_path):
    c = compare(_found(tmp_path, BROKEN), findings(Ledger(str(tmp_path / "e.db"))))
    assert c["first"]["result"] == NOT_DETERMINED


def test_a_new_cause_in_the_second_report_is_named(tmp_path):
    after = _found(tmp_path, _later(HEALTHY + [_row("volatile_system", 50, 0.1, at=5.0, legit=False)]), "after.db")
    c = compare(_found(tmp_path, HEALTHY), after)
    assert c["first"] is None and [n["cause"] for n in c["new_causes"]] == ["volatile_system"]
    assert "New in the second report" in render_compare(c)


def test_notes_name_what_makes_two_reports_hard_to_compare(tmp_path):
    before = _found(tmp_path, BROKEN)
    notes = lambda after: " ".join(compare(before, after)["notes"])  # noqa: E731
    assert "compared with itself" in notes(before)
    assert "overlap in time" in notes(_found(tmp_path, _later(BROKEN, 1.0), "o.db"))
    assert "older than the first" in " ".join(compare(_found(tmp_path, _later(BROKEN), "x.db"), before)["notes"])
    switched = [(LedgerEntry(**{**e.__dict__, "model": "claude-sonnet-4-5"}), at) for e, at in _later(BROKEN)]
    assert "models differ" in notes(_found(tmp_path, switched, "m.db"))
    old = copy.deepcopy(before)
    del old["covers"]  # a report saved by 0.19.0
    assert "does not say when" in " ".join(compare(old, before)["notes"])
    assert "deadlines" in notes(before) and "outcomes are missing" in notes(before)


def test_a_partly_priced_report_shows_no_cost(tmp_path):
    after = _found(tmp_path, _later(HEALTHY + [_row("none", at=9.0, cost=None)]), "after.db")
    with_none = copy.deepcopy(after)
    with_none["summary"]["requests_priced"] -= 1
    c = compare(_found(tmp_path, BROKEN), with_none)
    assert c["after"]["cost_usd"] is None and "only when every request" in " ".join(c["notes"])


def test_cost_per_successful_task_is_shown_when_outcomes_are(tmp_path):
    led = _ledger(tmp_path / "t.db", [(LedgerEntry(**{**e.__dict__, "task_id": "T"}), at) for e, at in BROKEN])
    led.set_task_outcome("T", True)
    f = findings(led)
    text = render_compare(compare(f, f))
    assert "cost per successful task" in text and "1 of 1" in text and "outcomes are missing" not in text


# -- the saved file -----------------------------------------------------------------------

@pytest.mark.parametrize("change", [
    lambda d: d.pop("findings"),
    lambda d: d["findings"].pop("cache_not_reported"),
    lambda d: d["findings"].__setitem__("shed_under_load", None),
    lambda d: d["findings"]["summary"].__setitem__("requests", "9"),
    lambda d: d["findings"]["summary"].__setitem__("avoidable_tokens", -1),
    lambda d: d["findings"]["summary"].__setitem__("cost_usd", float("nan")),
    lambda d: d["findings"].__setitem__("waste", None),
    lambda d: d["findings"]["waste"][0].pop("what"),
    lambda d: d["findings"].__setitem__("instructions_uncached", [{}]),
    lambda d: d["findings"].__setitem__("tasks", {"resolved": "1"}),
    lambda d: d["findings"].__setitem__("covers", {"models": "m"}),
])
def test_a_malformed_report_is_refused(tmp_path, change):
    data = {"findings": _found(tmp_path, BROKEN)}
    change(data)
    path = tmp_path / "before.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ReportError):
        load_report(str(path))


def test_the_command_from_the_first_report_to_the_check(tmp_path, capsys):
    path = str(tmp_path / "l.db")
    _ledger(path, BROKEN)
    assert main(["report", "--ledger", path]) == 0
    out = capsys.readouterr().out
    assert out.startswith("What to change first") and f"prefixwise report --ledger {path} --json > before.json" in out
    assert main(["report", "--ledger", path, "--json"]) == 0
    before = tmp_path / "before.json"
    before.write_text(capsys.readouterr().out)
    _ledger(path, [(LedgerEntry(**{**e.__dict__, "request_id": f"new-{at}"}), at) for e, at in _later(HEALTHY)])
    # the whole ledger still holds the old miss; the window holds the rerun alone
    main(["report", "--ledger", path, "--before", str(before), "--json"])
    assert json.loads(capsys.readouterr().out)["first"]["result"] == STILL_PRESENT
    main(["report", "--ledger", path, "--since", "100", "--before", str(before), "--json"])
    c = json.loads(capsys.readouterr().out)
    assert c["first"]["result"] == NOT_PRESENT and c["next"]["status"] == NONE_NEEDED


def test_refusals(tmp_path, capsys):
    path = str(tmp_path / "l.db")
    _ledger(path, BROKEN)
    for wrong, said in ((path, "is a ledger, not a saved report"), (str(tmp_path / "no.json"), "cannot read")):
        assert main(["report", "--ledger", path, "--before", wrong]) == 2
        assert said in capsys.readouterr().err
    (tmp_path / "rows.jsonl").write_text('{"a": 1}\n{"a": 2}\n')
    assert main(["report", "--ledger", path, "--before", str(tmp_path / "rows.jsonl")]) == 2
    assert "not a saved report" in capsys.readouterr().err
    assert main(["report", "--ledger", path, "--before", "x", "--share"]) == 2
    assert "--before cannot be combined with --share" in capsys.readouterr().err


def test_the_page_says_the_same_and_escapes_it(tmp_path):
    led = _ledger(tmp_path / "l.db", HEALTHY)
    page = render_html(led)
    assert "What to change first" in page and "No change needed." in page and "Compare after fix" not in page
    before = _found(tmp_path, BROKEN, "b.db")
    before["waste"][0]["what"] = "<img src=x>"
    page = render_html(led, before=("<b>.json", before))
    body = page.split("</head>")[1]
    assert "Workload match: unknown." in body and "What to change next" in body
    assert "<img" not in body and "<b>.json" not in body
    page = render_html(_ledger(tmp_path / "c.db", BROKEN), command="prefixwise report --ledger c.db")
    assert "prefixwise report --ledger c.db --json &gt; before.json" in page


def test_the_demo_ends_with_the_check_and_no_action_needed(tmp_path, capsys):
    assert main(["demo", "--keep", str(tmp_path / "d"), "--no-color", "--pause", "0"]) == 0
    after = capsys.readouterr().out.split("act 5: the fix")[1]
    assert "Workload match: unknown" in after and "No change needed." in after
    assert "the demo itself sent the same nine scripted turns twice" in after
    assert load_report(str(tmp_path / "d" / "before.json"))["summary"]["requests"] == 9
