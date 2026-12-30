"""Local bill reconciliation for a single org. See docs/API.md for the v1 JSON contract."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from typing import Literal, TypedDict

from .ledger import Ledger
from .records import owner_label


class Bill(TypedDict):
    org: str
    since: float
    until: float
    currency: str
    total: str


class Assignment(TypedDict):
    org: str
    request_id: str
    customer: str | None
    feature: str | None


class Spend(TypedDict):
    requests: int
    requests_priced: int
    requests_unpriced: int
    priced_cost: str | None
    total_cost: str | None


class Report(TypedDict):
    schema_version: Literal[1]
    currency: Literal["USD"]
    since: float
    until: float
    bill_total: str
    observed: Spend
    by_customer: dict[str, Spend]
    by_feature: dict[str, Spend]
    by_team: dict[str, Spend]
    bill_minus_cost: str | None
    status: Literal["match", "mismatch", "unknown"]


def _amount(value: Decimal) -> str:
    return format(value.normalize(), "f")


@dataclass
class _Spend:
    requests: int = 0
    priced: int = 0
    cost: Decimal = Decimal(0)

    def add(self, price: Decimal | None) -> None:
        self.requests += 1
        if price is not None:
            self.priced += 1
            self.cost += price

    def result(self) -> Spend:
        subtotal = _amount(self.cost) if self.priced else None
        missing = self.requests - self.priced
        return Spend(requests=self.requests, requests_priced=self.priced, requests_unpriced=missing,
                     priced_cost=subtotal, total_cost=None if missing else subtotal)


def _groups(dimension: str, groups: dict[str | None, _Spend]) -> dict[str, Spend]:
    # Alias by first appearance, not by sorting, hashing or sanitizing private labels.
    assigned = (spend for label, spend in groups.items() if label is not None)
    result = {f"{dimension}_{i}": spend.result() for i, spend in enumerate(assigned, 1)}
    if None in groups:
        result["unassigned"] = groups[None].result()
    return result


def _label(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("dimension must be text or null")
    return value if value.strip() else None


def _assignments(org: str, assignments: Iterable[Assignment]) -> dict[str, tuple[str | None, str | None]]:
    labels = {}
    for item in assignments:
        if not isinstance(item, dict) or item.keys() != Assignment.__required_keys__ or item["org"] != org:
            raise ValueError("expected an assignment for the selected org")
        request = item["request_id"]
        if not isinstance(request, str) or not request.strip() or request in labels:
            raise ValueError("expected a unique request id per assignment")
        labels[request] = (_label(item["customer"]), _label(item["feature"]))
    return labels


def reconcile(ledger: Ledger, *, org: str, ledger_currency: str, bill: Bill,
              assignments: Iterable[Assignment] = ()) -> Report:
    """Compare one org's recorded request costs in [bill.since, bill.until) to its USD bill.

    Supply customer and feature by request; team comes from the ledger. Missing prices
    leave the comparison unknown. Invalid scope, ambiguous IDs or unmatched assignments
    raise ValueError. No task joins, outcome filters, repricing or currency conversion.
    """
    if not isinstance(bill, dict) or bill.keys() != Bill.__required_keys__:
        raise ValueError("expected a bill with org, currency, total, since and until")
    if not owner_label(org) or bill["org"] != org:
        raise ValueError("expected a bill for the selected org")
    if ledger_currency != "USD" or bill["currency"] != "USD":
        raise ValueError("both ledger and bill must be in USD")
    since, until = bill["since"], bill["until"]
    if not all(type(t) in (int, float) and abs(t) <= 2**53 for t in (since, until)) or since >= until:
        raise ValueError("expected increasing finite Unix timestamps")
    if not isinstance(bill["total"], str) or not re.fullmatch(r"[0-9]{1,328}(?:\.[0-9]{1,324})?", bill["total"]):
        raise ValueError("expected a nonnegative decimal bill total as text")
    billed = Decimal(bill["total"])
    labels = _assignments(org, assignments)
    seen = set()
    observed = _Spend()
    customers = defaultdict(_Spend)
    features = defaultdict(_Spend)
    teams = defaultdict(_Spend)
    # SQLite REAL round-trip decimals need at most 309 whole and 324 fractional
    # places. Even a 19-digit row count adds at most 19 whole places. Do not let
    # the caller's Decimal precision round a sum or erase a small discrepancy.
    with localcontext(Context(prec=660)), ledger.reader() as conn:
        rows = conn.execute("""SELECT request_id, cost, team FROM entries
                               WHERE org = ? AND recorded_at >= ? AND recorded_at < ? ORDER BY id""",
                            (org, since, until))
        for request, cost, team in rows:
            if not isinstance(request, str) or not request.strip() or request in seen:
                raise ValueError("expected a unique request id per ledger row in scope")
            seen.add(request)
            customer, feature = labels.pop(request, (None, None))
            price = Decimal(str(cost)) if isinstance(cost, (int, float)) and math.isfinite(cost) and cost >= 0 else None
            observed.add(price)
            customers[customer].add(price)
            features[feature].add(price)
            teams[_label(team)].add(price)
        if labels:
            raise ValueError("assignment outside the selected ledger rows")
        spend = observed.result()
        gap = billed - observed.cost if spend["total_cost"] is not None else None
        return Report(schema_version=1, currency="USD", since=since, until=until, bill_total=_amount(billed),
                      observed=spend, by_customer=_groups("customer", customers), by_feature=_groups("feature", features),
                      by_team=_groups("team", teams), bill_minus_cost=_amount(gap) if gap is not None else None,
                      status="unknown" if gap is None else "match" if gap == 0 else "mismatch")
