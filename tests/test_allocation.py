"""The same request spend, viewed three ways and checked against one bill."""

import json
from decimal import Decimal, localcontext

import pytest

from prefixwise import Ledger, metrics
from prefixwise.allocation import reconcile
from prefixwise.ledger import LedgerEntry


ORG = "private-org"
BILL = dict(org=ORG, since=10, until=20, currency="USD", total="0.60")


def add(ledger, request, cost, *, at=10, org=ORG, team="private-team", failed=False, task="private-task"):
    ledger.record(LedgerEntry(session_id="private-session", agent_id="private-agent", provider="private-provider",
                              model="private-model", cause="none", prompt_tokens=0, cached_tokens=0,
                              avoidable_tokens=0, avoidable_cost=1, cost=cost, request_id=request, task_id=task,
                              org=org, team=team, project="private-project", status=502 if failed else 200,
                              error="upstream_dropped" if failed else None), at=at)


def assign(request, customer="private-customer", feature="private-feature"):
    return dict(org=ORG, request_id=request, customer=customer, feature=feature)


def report(ledger, *assignments, **bill):
    return reconcile(ledger, org=ORG, ledger_currency="USD", bill={**BILL, **bill}, assignments=assignments)


def test_retries_and_billed_failures_count_once_per_call_not_per_task_or_dimension():
    ledger = Ledger()
    add(ledger, "private-attempt", 0.1, failed=True)
    add(ledger, "private-retry", 0.2)
    ledger.set_task_outcome("private-task", True)
    ledger.set_task_outcome("private-task", False)
    add(ledger, "private-third", 0.3, task=None, team=None, at=19.5)
    add(ledger, "private-attempt", 999, org="private-other")
    add(ledger, "private-before", 9, at=9.9)
    add(ledger, "private-after", None, at=20)
    baseline = metrics.summary(ledger)
    r = report(ledger, assign("private-retry", feature="private-alt"), assign("private-attempt"),
               assign("private-third", customer="private-other", feature=None))
    assert metrics.summary(ledger) == baseline
    raw = json.dumps(r, allow_nan=False)
    assert "private" not in raw and json.loads(raw) == r
    assert (r["schema_version"], r["currency"], r["since"], r["until"]) == (1, "USD", 10, 20)
    assert (r["status"], r["bill_total"], r["bill_minus_cost"]) == ("match", "0.6", "0")
    assert r["observed"] == dict(requests=3, requests_priced=3, requests_unpriced=0,
                                 priced_cost="0.6", total_cost="0.6")
    for dimension, costs in [("customer", {"customer_1": "0.3", "customer_2": "0.3"}),
                             ("feature", {"feature_1": "0.1", "feature_2": "0.2", "unassigned": "0.3"}),
                             ("team", {"team_1": "0.3", "unassigned": "0.3"})]:
        groups = r["by_" + dimension]
        assert {name: group["total_cost"] for name, group in groups.items()} == costs
        assert sum(group["requests"] for group in groups.values()) == 3
        assert sum(Decimal(group["priced_cost"]) for group in groups.values()) == Decimal(r["bill_total"])


@pytest.mark.parametrize("bill, gap", [("0.30000000000000000000000000001", "0.00000000000000000000000000001"),
                                      ("0.29", "-0.01")])
def test_exact_mismatch_in_either_direction_even_with_low_ambient_precision(bill, gap):
    ledger = Ledger()
    add(ledger, "a", 0.1)
    add(ledger, "b", 0.2)
    with localcontext() as context:
        context.prec = 1
        r = report(ledger, total=bill)
    assert r["status"] == "mismatch" and r["bill_minus_cost"] == gap
    assert r["by_customer"] == r["by_feature"] == {"unassigned": r["observed"]}


def test_large_spend_does_not_hide_a_small_price_or_overflow_a_float_sum():
    ledger = Ledger()
    add(ledger, "a", 1e308)
    add(ledger, "b", 1e308)
    add(ledger, "c", 5e-324)
    bill = "2" + "0" * 308
    tiny = "0." + "0" * 323 + "5"
    r = report(ledger, total=bill)
    assert r["observed"]["total_cost"] == bill + tiny[1:]
    assert r["bill_minus_cost"] == "-" + tiny and r["status"] == "mismatch"


@pytest.mark.parametrize("missing", [None, -1, float("inf"), float("nan"), "not-a-price"])
def test_partial_price_coverage_never_matches_a_bill_equal_to_the_subtotal(missing):
    ledger = Ledger()
    add(ledger, "a", 0.6)
    add(ledger, "b", missing, failed=True, team="private-second")
    r = report(ledger, assign("a"), assign("b"))
    assert r["observed"] == dict(requests=2, requests_priced=1, requests_unpriced=1,
                                 priced_cost="0.6", total_cost=None)
    assert r["by_customer"]["customer_1"] == r["by_feature"]["feature_1"] == r["observed"]
    assert r["by_team"]["team_1"]["total_cost"] == "0.6"
    assert r["by_team"]["team_2"]["priced_cost"] is r["by_team"]["team_2"]["total_cost"] is None
    assert r["status"] == "unknown" and r["bill_minus_cost"] is None
    json.dumps(r, allow_nan=False)


def test_empty_is_unknown_but_a_real_zero_price_can_match():
    ledger = Ledger()
    empty = report(ledger, total="0")
    assert empty["status"] == "unknown" and empty["observed"]["total_cost"] is None
    assert empty["bill_minus_cost"] is None and not empty["by_team"]
    add(ledger, "a", 0)
    r = report(ledger, total="0")
    assert r["observed"]["total_cost"] == "0" and r["status"] == "match"


def test_labels_cannot_impersonate_unassigned_or_other_aliases():
    ledger = Ledger()
    add(ledger, "a", 1, team="unassigned")
    add(ledger, "b", 2, team="team_1")
    add(ledger, "c", 3, team=None)
    r = report(ledger, assign("a", "unassigned", "private\n<script>"), assign("b", "customer_1", "private2"))
    assert "private" not in json.dumps(r) and "script" not in json.dumps(r)
    for dim in ("customer", "team", "feature"):
        assert {k: v["total_cost"] for k, v in r["by_" + dim].items()} == {
            dim + "_1": "1", dim + "_2": "2", "unassigned": "3"}


@pytest.mark.parametrize("changes", [dict(org="private-other"), dict(currency="EUR"), dict(since=20),
                                     dict(until=float("inf")), dict(since=True), dict(provider="private-p"),
                                     *(dict(total=t) for t in (0.6, "-1", "NaN", "Inf", "1e99999", None))])
def test_refuse_unusable_or_differently_scoped_bills(changes):
    with pytest.raises(ValueError) as error:
        report(Ledger(), **changes)
    assert "private" not in str(error.value)


@pytest.mark.parametrize("currency", ["USD", "EUR"])
def test_cannot_relabel_ledger_dollars(currency):
    with pytest.raises(ValueError):
        reconcile(Ledger(), org=ORG, ledger_currency="EUR", bill={**BILL, "currency": currency})


@pytest.mark.parametrize("request_id", [None, " ", "private-id"])
def test_ambiguous_ledger_identity_fails_closed(request_id):
    ledger = Ledger()
    add(ledger, "private-id", 0.3)
    add(ledger, request_id, 0.3)
    with pytest.raises(ValueError) as error:
        report(ledger)
    assert "private" not in str(error.value)


@pytest.mark.parametrize("assignments", [[assign("a"), assign("a")], [assign("private-outside")],
                                         [{**assign("a"), "org": "private-other"}], [assign("a", customer=42)]])
def test_assignment_join_is_tenant_scoped_and_one_to_one(assignments):
    ledger = Ledger()
    add(ledger, "a", 0.6)
    add(ledger, "private-outside", 1, org="private-other")
    with pytest.raises(ValueError) as error:
        report(ledger, *assignments)
    assert "private" not in str(error.value)
