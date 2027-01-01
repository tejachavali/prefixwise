"""Read a finished local version history. Temporal association is not evidence of cause."""

from __future__ import annotations

import os
from typing import Literal, TypedDict

from . import repeated, trace_file

MAX_BYTES = 1024 * 1024
MAX_SNAPSHOTS = 1024
_FIELDS = ("deploy", "prompt_version", "model", "settings")
_TAGS = ("tenant", "scope", "event_id", *_FIELDS)
_ROW = {"sequence", "at_ns", *_TAGS}
_HEADER = {"version", "complete_through_ns", "last_sequence", "snapshots"}


class Change(TypedDict):
    field: str
    before_regression_ns: int
    from_version: int
    to_version: int


class Observed(TypedDict):
    version: Literal[1]
    status: Literal["observed"]
    evidence: Literal["temporal_association_only"]
    changes: list[Change]
    net_changed: list[str]
    reverted: list[str]


class Unknown(TypedDict):
    version: Literal[1]
    status: Literal["unknown"]
    reason: str


def _unknown(reason: str) -> Unknown:
    return {"version": 1, "status": "unknown", "reason": reason}


def _validate(doc, tenant: str, scope: str, baseline_ns: int, regression_ns: int) -> str | None:
    if (not isinstance(doc, dict) or doc.keys() != _HEADER or type(doc["version"]) is not int
            or doc["version"] != 1 or not isinstance(doc["snapshots"], list)):
        return "invalid_history"
    rows = doc["snapshots"]
    if len(rows) > MAX_SNAPSHOTS:
        return "too_large"
    if (not rows or type(doc["last_sequence"]) is not int or doc["last_sequence"] != len(rows) - 1
            or type(doc["complete_through_ns"]) is not int or doc["complete_through_ns"] != regression_ns):
        return "incomplete_history"

    seen = set()
    previous_ns = baseline_ns - 1
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or row.keys() != _ROW or not all(repeated._tag(row[k]) for k in _TAGS):
            return "invalid_history"
        if row["tenant"] != tenant or row["scope"] != scope:
            return "scope_mismatch"
        if row["event_id"] in seen:
            return "invalid_history"
        seen.add(row["event_id"])
        if type(row["sequence"]) is not int or row["sequence"] != i:
            return "incomplete_history"
        at = row["at_ns"]
        if type(at) is not int or not previous_ns < at < regression_ns or (i == 0 and at != baseline_ns):
            return "invalid_timing"
        previous_ns = at
    return None


def _summarize(rows: list[dict], regression_ns: int) -> Observed:
    # Number each field's versions independently, only within this report. A return to a
    # previous value gets its old number, even after intervening updates to other fields.
    versions = {k: {rows[0][k]: 1} for k in _FIELDS}
    changes: list[Change] = []
    for previous, current in zip(rows, rows[1:]):
        for k, numbers in versions.items():
            if previous[k] != current[k]:
                changes.append({"field": k, "before_regression_ns": regression_ns - current["at_ns"],
                                "from_version": numbers[previous[k]],
                                "to_version": numbers.setdefault(current[k], len(numbers) + 1)})
    net = [k for k in _FIELDS if rows[-1][k] != rows[0][k]]
    return {"version": 1, "status": "observed", "evidence": "temporal_association_only", "changes": changes,
            "net_changed": net, "reverted": [k for k in _FIELDS if len(versions[k]) > 1 and k not in net]}


def changes_before(path: str | os.PathLike[str], *, tenant: str, scope: str, baseline_ns: int,
                   regression_ns: int) -> Observed | Unknown:
    """Compare a v1 JSON history against a known-good baseline, strictly before a regression.

    Supply independently trusted tenant and workload scope tags and Unix nanoseconds. Example:
    changes_before("history.json", tenant="a" * 64, scope="b" * 64, baseline_ns=100, regression_ns=200).
    The first snapshot must be at baseline_ns. Coverage must include regression_ns, but a change
    at that instant is ambiguous. Invalid or incomplete evidence returns unknown, not an empty diff.
    See docs/change_history.md for the export contract. Does not detect or explain the regression.
    """
    if (not all(type(x) is str and repeated._tag(x) for x in (tenant, scope))
            or type(baseline_ns) is not int or type(regression_ns) is not int
            or not 0 <= baseline_ns < regression_ns < 2**63):
        return _unknown("invalid_query")
    if not hasattr(os, "O_NOFOLLOW"):
        return _unknown("unreadable")
    try:
        raw = trace_file._read_regular(path)
    except (OSError, TypeError, ValueError):
        return _unknown("unreadable")
    if len(raw) > MAX_BYTES:
        return _unknown("too_large")
    try:
        doc = trace_file._parse(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        return _unknown("invalid_history")
    reason = _validate(doc, tenant, scope, baseline_ns, regression_ns)
    if reason:
        return _unknown(reason)
    return _summarize(doc["snapshots"], regression_ns)
