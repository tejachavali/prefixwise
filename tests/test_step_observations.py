"""Separate signals in one synthetic OTLP request. Step numbers are export order."""

import json

import pytest

from prefixwise import execution, trace_file
from prefixwise.step_observations import report
from test_agent_findings import ORIGIN, SECOND, during, read, tool
from test_inspect import MARK, chat, otlp, row, span, write

LIMITS = {"execute_tool": 5 * SECOND, "chat": 10 * SECOND, "retrieval": 4 * SECOND}


def request(*, failed=True, slow=True):
    # Child before parent; healthy retrieval overlaps both signals.
    return [during(chat(2, 1), 6, 22 if slow else 16),
            during(span(3, 1, gen_ai__operation__name="retrieval"), 7, 10),
            during(dict(span(1), kind=2), 0, 30), tool(4, 3, 8, failed=failed)]


def test_two_signals_exact_steps_and_shared_time(tmp_path):
    rows = request()
    loaded = trace_file.load(write(tmp_path, otlp(*rows)), show_tool_names=True)
    result = report(loaded, latency_limits_ns=LIMITS)
    assert result["root_step"] == 2 and result["root_ns"] == 30 * SECOND
    assert result["latency"] == execution.analyze(loaded)["latency"]
    assert result["latency_limits_ns"] == LIMITS and not result["unknowns"]
    assert result["observations"] == [
        {"step": 0, "parent_step": 2, "operation": "chat", "kind": "latency_over_limit",
         "start_ns": 6 * SECOND, "duration_ns": 16 * SECOND},
        {"step": 3, "parent_step": 2, "operation": "execute_tool", "kind": "failure",
         "start_ns": 3 * SECOND, "duration_ns": 5 * SECOND},
    ]
    assert (result["occupied_ns"], result["shared_ns"]) == (19 * SECOND, 2 * SECOND)
    text = json.dumps(result, allow_nan=False)
    assert json.loads(text) == result
    for value in (MARK, "query_catalog", rows[0]["traceId"], rows[0]["spanId"], str(ORIGIN)):
        assert value not in text


@pytest.mark.parametrize("failed,slow,kinds", [(False, False, []), (False, True, ["latency_over_limit"]),
                                              (True, False, ["failure"])])
def test_matched_controls_at_limit_is_not_over(failed, slow, kinds):
    result = report(read(*request(failed=failed, slow=slow)), latency_limits_ns=LIMITS)
    assert [obs["kind"] for obs in result["observations"]] == kinds
    assert not result["unknowns"] and result["shared_ns"] == 0
    if not kinds:
        assert result["occupied_ns"] == 0


def test_same_operation_same_name_nested_and_touching_do_not_merge():
    # Three-way overlap 6..8 counts once in shared time. The last failure just touches the first.
    rows = [during(dict(span(1), kind=2), 0, 20), tool(2, 2, 12), tool(3, 4, 10, parent=2),
            tool(4, 6, 8), tool(5, 12, 15)]
    result = report(read(*rows), latency_limits_ns=LIMITS)
    assert [(o["step"], o["parent_step"], o["kind"], o["start_ns"]) for o in result["observations"]] == [
        (1, 0, "failure", 2 * SECOND), (2, 1, "failure", 4 * SECOND),
        (3, 0, "failure", 6 * SECOND), (4, 0, "failure", 12 * SECOND)]
    assert (result["occupied_ns"], result["shared_ns"]) == (13 * SECOND, 6 * SECOND)


@pytest.mark.parametrize("gap", ["duplicate_id", "missing_parent", "multiple_traces", "flat_ledger"])
def test_do_not_join_ambiguous_or_unrelated_steps(gap):
    rows = request()
    if gap == "duplicate_id":
        rows[1]["spanId"] = rows[0]["spanId"]
    elif gap == "missing_parent":
        rows[3]["parentSpanId"] = f"{99:016x}"
    elif gap == "multiple_traces":
        rows.append(during(span(1, trace=2), 0, 30))
    loaded = trace_file.load_bytes(json.dumps(row()).encode()) if gap == "flat_ledger" else read(*rows)
    result = report(loaded, latency_limits_ns=LIMITS)
    assert result["unknowns"] == [{"step": None, "reason": gap}]
    assert result["root_step"] is result["occupied_ns"] is result["shared_ns"] is None
    assert not result["observations"]
    if gap != "flat_ledger":
        assert result["latency"]["failed"] == 1  # record evidence remains, not assigned to one request


def test_incomplete_clock_keeps_step_evidence_but_not_shared_time():
    rows = request()
    del rows[3]["endTimeUnixNano"]
    result = report(read(*rows), latency_limits_ns=LIMITS)
    assert result["unknowns"] == [{"step": 3, "reason": "invalid_timing"}]
    assert [(o["step"], o["duration_ns"]) for o in result["observations"]] == [(0, 16 * SECOND), (3, None)]
    assert all(o["start_ns"] is None for o in result["observations"])
    assert result["occupied_ns"] is result["shared_ns"] is None


def test_dropped_attributes_leave_explicit_failure_but_no_success_comparison():
    rows = request()
    rows[0]["droppedAttributesCount"] = rows[3]["droppedAttributesCount"] = 1
    result = report(read(*rows), latency_limits_ns=LIMITS)
    assert result["unknowns"] == [{"step": i, "reason": "dropped_attributes"} for i in (0, 3)]
    failure, = result["observations"]
    assert failure["step"] == 3 and failure["kind"] == "failure"


@pytest.mark.parametrize("limits", [{"chat": False}, {"chat": 1.2}, {"chat": -1}, {"unrecognized": 1}])
def test_reject_invalid_limits(limits):
    with pytest.raises(ValueError):
        report(read(*request()), latency_limits_ns=limits)
