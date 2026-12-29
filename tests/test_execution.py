"""Synthetic operation records and interval arithmetic; no service or clock needed."""

import json

import pytest

from prefixwise.execution import analyze, reply_exposure
from prefixwise.trace_file import load_bytes


def _row(start=None, duration=None, reply=None, *, op="embeddings", parent=0, **flags):
    return {"operation": op, "parent": parent, "failed": False, "dropped": False, "duration_ns": duration,
            "siblings_start_ns": start, "reply_ns": reply, "correct": None, "invalid": False,
            "cause": None, "priced": False, "secondary_retry": False, **flags}


def _root(duration=100, **flags):
    return _row(duration=duration, op="request", parent=None, **flags)


def _report(*records, **gaps):
    return analyze({"source": "otlp", "records": records, "gaps": gaps})


def test_replies_are_relative_to_parent_ready_not_child_start():
    # Three replies wait through the first 6 ns, two through the next 2, one through the last 4.
    assert reply_exposure(30, [(1, 6, 9), (9, 2, 12), (13, 4, 22)]) == (26, 43)
    big = 2**61 + 1
    assert reply_exposure(big, [(0, big, big)]) == (big, big)


@pytest.mark.parametrize("intervals", [[], [(0, 0, 1)], [(-1, 4, 4)], [(1, 3, 3)], [(0, 1, 11)],
                                       [(0, 2, 4), (3, 1, 5)], [(1, 1, None)], [(False, 2, 3)], [(1, 2.0, 3)]])
def test_reject_incomplete_or_inconsistent_replies(intervals):
    assert reply_exposure(10, intervals) is None


def test_serial_groups_in_clock_order_and_partial_exposure():
    result = _report(_root(), _row(6, 3, 10), _row(2, 4, 6),
                     _root(), _row(1, 2, 4, parent=3), _row(4, 3, parent=3),
                     _root(), _row(0, 1, parent=6))
    e = result["execution"]
    assert e["parents"] == 3 and e["linked_children"] == 5
    assert e["widths"] == [{"width": 1, "parents": 1}, {"width": 2, "parents": 2}]
    assert e["serial_groups"] == e["comparable_groups"] == e["sibling_groups"] == 2
    assert e["peak_siblings"] == 1 and e["simultaneous_start_groups"] == 0
    assert e["union_ns"] == {"samples": 2, "p50": 5, "p95": 7, "p99": 7}
    assert e["reply_exposure"] == {"groups": 1, "requests": 2, "overlap_ns": 11, "reply_ns": 16}
    assert result["workload"] == {"records": 8, "failed": 0, "model_calls": 5,
                                  "operations": {"request": 3, "embeddings": 5}}
    assert "2 of 2" in result["findings"][0]["what"]
    assert "independent" in result["findings"][0]["next"]


def test_overlap_chain_nested_intervals_ties_and_boundary():
    # First group: a connected chain, not all concurrent. Second: a serial boundary after overlap.
    e = _report(_root(), _row(0, 4), _row(0, 1), _row(2, 4), _row(5, 2),
                _root(), _row(1, 5, parent=5, op="chat"), _row(2, 1, parent=5),
                _row(6, 3, parent=5))["execution"]
    assert e["peak_siblings"] == 2 and e["simultaneous_start_groups"] == 1
    assert e["serial_groups"] == 0 and e["overlap_groups"] == e["mixed_groups"] == 1
    assert e["union_ns"] == {"samples": 2, "p50": 7, "p95": 8, "p99": 8}
    assert e["by_operation"]["embeddings"]["overlap_groups"] == 1
    assert e["by_operation"]["mixed"]["mixed_groups"] == 1
    assert e["reply_exposure"] is None


def test_mixed_operations_and_late_replies_cannot_establish_common_exposure():
    for second in (_row(5, 2, 7, op="chat"), _row(3, 4, 7)):
        e = _report(_root(), _row(1, 2, 4), second)["execution"]
        assert e["serial_groups"] == 1 and e["reply_exposure"] is None


@pytest.mark.parametrize("child", [_row(1, 4, failed=True), _row(1, 4, dropped=True), _row(1, 4, timing_invalid=True),
                                   _row(), _row(2, 0), _row(99, 2), _row(None, 3)])
def test_bad_child_does_not_silently_turn_overlap_into_serial(child):
    result = _report(_root(), _row(0, 3, 3), child, _row(4, 4, 9))
    e = result["execution"]
    assert e["widths"] == [{"width": 3, "parents": 1}]
    assert e["unknown_groups"] == 1 and e["serial_groups"] == e["comparable_groups"] == 0
    assert e["peak_siblings"] is e["union_ns"] is e["reply_exposure"] is None
    assert not result["findings"]


@pytest.mark.parametrize("gap", ["missing_parent", "duplicate_id", "cycle", "several_roots", "missing_identity"])
def test_no_comparison_when_links_are_not_reliable(gap):
    e = _report(_root(), _row(1, 1, 2), _row(2, 1, 3), **{gap: 1})["execution"]
    assert e["unknown_groups"] == 1 and e["reply_exposure"] is None


def test_latency_coverage_zero_and_nearest_ranks():
    result = _report(_root(failed=True), *(_row(0, n) for n in reversed(range(100))),
                     _row(), _row(timing_invalid=True), _row(0, 1000, failed=True))
    latency = result["latency"]
    assert latency["unit"] == "ns" and latency["samples"] == 100 and latency["failed"] == 2
    assert latency["operations"]["embeddings"] == {
        "samples": 100, "p50": 49, "p95": 94, "p99": 98, "failed": 1, "missing": 1, "invalid": 1}
    assert latency["operations"]["request"]["p50"] is None
    assert result["execution"]["unknown_groups"] == 1


def test_ledger_uses_api_not_edge_and_has_no_sibling_evidence():
    row = dict(request_id="r", api="chat", cause=None, prompt_tokens=9, cached_tokens=0,
               avoidable_tokens=0, latency_ms=1.25)
    result = analyze(load_bytes(json.dumps(row).encode()))
    assert result["workload"]["operations"] == {"chat": 1}
    assert result["latency"]["operations"]["chat"]["p99"] == 1_250_000
    assert result["execution"]["sibling_groups"] == 0 and not result["findings"]


def test_no_usable_evidence_or_free_text():
    result = _report(_row(parent=None, op="not-a-public-operation"))
    assert "not-a-public-operation" not in json.dumps(result)
    assert result["workload"]["operations"] == {"unknown": 1}
    assert result["latency"]["missing"] == 1 and result["latency"]["samples"] == 0
    assert result["execution"]["peak_siblings"] is None and not result["findings"]
