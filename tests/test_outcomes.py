"""A whole-selection estimate needs more evidence than the resolved subset."""

import json

import pytest

from prefixwise import metrics
from prefixwise.cli import main
from prefixwise.ledger import Ledger, LedgerEntry


def add(led, task, cost, at=10, session="hidden-session", error=None, **owner):
    led.record(LedgerEntry(session_id=session, agent_id="hidden-agent", provider="hidden-provider",
                           model="hidden-model", cause="none", prompt_tokens=10, cached_tokens=0,
                           avoidable_tokens=0, avoidable_cost=None, task_id=task, cost=cost, error=error, **owner), at=at)


def test_current_outcomes_across_sessions_and_failed_task_spend(tmp_path, capsys):
    path = str(tmp_path / "ledger.db")
    led = Ledger(path)
    add(led, "hidden-a", 0.10)
    add(led, "hidden-a", 0.20, session="hidden-other")
    add(led, "hidden-b", 0.30)
    add(led, "hidden-c", 0.40)
    led.set_task_outcome("hidden-a", False)
    led.set_task_outcome("hidden-a", True)
    led.set_task_outcome("hidden-b", False)
    led.set_task_outcome("hidden-c", True)
    led.set_task_outcome("hidden-orphan", True)
    baseline = metrics.summary(led)
    led.close()
    args = ["outcomes", "--ledger", path]
    assert main(args + ["--json"]) == 0
    raw = capsys.readouterr().out
    assert "hidden" not in raw
    r = json.loads(raw)
    assert r["tasks_total"] == r["tasks_resolved"] == 3
    assert r["tasks_successful"] == 2 and r["tasks_failed"] == 1
    assert r["requests_priced"] == r["requests_all"] == 4
    assert r["priced_cost_usd"] == 1 and not r["blockers"]
    assert r["cost_per_successful_task_usd"] == baseline["cost_per_successful_task_usd"] == 0.5
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "hidden" not in text and "including failed tasks): $0.5000" in text


def test_gaps_outside_resolved_subset_do_not_change_existing_metric():
    led = Ledger()
    add(led, "a", 1)
    led.set_task_outcome("a", True)
    add(led, "b", 2)
    add(led, "b", None)
    add(led, "", 3)
    add(led, None, None)
    add(led, "c", 20, error="upstream_dropped")
    led.set_task_outcome("c", False)
    r = metrics.outcomes(led)
    assert metrics.summary(led)["cost_per_successful_task_usd"] == 1
    assert r["cost_per_successful_task_usd"] is None
    assert r["tasks_unresolved"] == r["tasks_failed"] == r["requests_failed"] == 1
    assert r["requests_unassigned"] == r["requests_unpriced"] == 2
    assert r["priced_cost_usd"] == 6 and r["requests_priced"] == 3
    assert set(r["blockers"]) == {"tasks_unresolved", "requests_unassigned", "requests_failed", "requests_unpriced"}


def test_empty_zero_success_and_free_are_distinct():
    led = Ledger()
    assert metrics.outcomes(led)["priced_cost_usd"] is None
    add(led, "a", 0)
    assert metrics.outcomes(led)["tasks_unresolved"] == 1
    led.set_task_outcome("a", False)
    assert metrics.outcomes(led)["blockers"] == ["no_success"]
    led.set_task_outcome("a", True)
    assert metrics.outcomes(led)["cost_per_successful_task_usd"] == 0


def test_half_open_window_checks_both_edges_even_for_failed_calls():
    led = Ledger()
    for task in ("a", "b", "c"):
        add(led, task, 1, at=10)
        led.set_task_outcome(task, True)
    add(led, "a", 1, at=9)
    add(led, "b", None, at=20, error="upstream_dropped")
    add(led, "elsewhere", None, at=21)
    r = metrics.outcomes(led, since=10, until=20)
    assert r["tasks_total"] == r["priced_cost_usd"] == 3
    assert r["tasks_cut"] == 2 and r["blockers"] == ["tasks_cut"]
    assert r["cost_per_successful_task_usd"] is None
    assert metrics.outcomes(led, until=20)["tasks_cut"] == 1
    assert metrics.outcomes(led, since=10)["tasks_cut"] == 1


@pytest.mark.parametrize("cost", [None, -1, float("inf"), float("nan"), 1e308])
def test_unusable_prices_or_sum_are_not_zero(cost):
    led = Ledger()
    for _ in range(2):
        add(led, "a", cost)
    led.set_task_outcome("a", True)
    r = metrics.outcomes(led)
    json.dumps(r, allow_nan=False)
    assert r["priced_cost_usd"] is r["cost_per_successful_task_usd"] is None
    assert r["blockers"] == (["cost_overflow"] if cost == 1e308 else ["requests_unpriced"])


def test_failed_call_is_not_a_free_success(tmp_path, capsys):
    path = str(tmp_path / "ledger.db")
    led = Ledger(path)
    add(led, "hidden-task", 1, error="hidden-error")
    led.set_task_outcome("hidden-task", True)
    led.close()
    args = ["outcomes", "--ledger", path]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "hidden" not in text and "unavailable" in text and "$" not in text
    for bounds in (["--since", "nan"], ["--until", "bad"], ["--since", "10", "--until", "10"]):
        assert main(args + bounds) == 2


@pytest.mark.parametrize("owner", [{"org": "different"}, {"team": "different"}, {"project": None}])
def test_global_outcome_does_not_prove_a_shared_id_means_one_task(owner):
    led = Ledger()
    labels = {"org": "one", "team": "two", "project": "three"}
    add(led, "shared", 1, at=9, **labels)
    add(led, "shared", 2, at=10, **(labels | owner))
    led.set_task_outcome("shared", True)
    r = metrics.outcomes(led)
    assert r["tasks_successful"] == r["tasks_mixed_scope"] == 1
    assert r["priced_cost_usd"] == 3 and r["cost_per_successful_task_usd"] is None
    assert r["blockers"] == ["tasks_mixed_scope"]
    assert metrics.outcomes(led, since=10)["blockers"] == ["tasks_cut", "tasks_mixed_scope"]
