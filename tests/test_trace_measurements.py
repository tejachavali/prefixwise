"""Synthetic timing and outcome metadata: preserve evidence, not clocks or free text."""

import json

import pytest

from prefixwise import trace_file
from test_inspect import MARK, chat, otlp, row, span, verdict


def load(*docs):
    return trace_file.load_bytes(b"\n".join(json.dumps(doc).encode() for doc in docs))


def timed(item, start, end):
    return dict(item, startTimeUnixNano=start, endTimeUnixNano=end)


def test_exact_relative_times_after_join_across_documents():
    origin = 1_780_000_000_000_000_001
    child = timed(span(2, 1, prefixwise__reply_ns=12), str(origin + 3), str(origin + 8))
    root = timed(span(1, prefixwise__reply_ns=20), origin, origin + 20)
    sibling = timed(span(3, 1, prefixwise__reply_ns=20), origin + 8, origin + 20)
    loaded = load(otlp(child), otlp(root, sibling))
    a, parent, b = loaded["records"]
    assert a["parent"] == b["parent"] == 1
    assert [r["duration_ns"] for r in (a, parent, b)] == [5, 20, 12]
    assert [r["siblings_start_ns"] for r in (a, parent, b)] == [3, None, 8]
    assert [r["reply_ns"] for r in (a, parent, b)] == [12, None, 20]
    for text in (MARK, child["traceId"], child["spanId"], str(origin)[:12]):
        assert text not in json.dumps(loaded)


@pytest.mark.parametrize("bad", [True, False, 0, -1, 1.0, None, [], {}, "", "01", "-1", " 1", "1e3", "１",
                                 "9" * 5000, 2**64, str(2**64)])
def test_bad_time_does_not_erase_cache_verdict(bad):
    call = chat(1, prompt=4000, cached=0, **verdict("history_edit", False, 3000))
    baseline = load(otlp(call))
    assert trace_file.review(baseline)["status"] == "review"
    for start, end in ((bad, 100), (1, bad)):
        result = load(otlp(timed(call, start, end)))
        record = result["records"][0]
        assert record["timing_invalid"] and record["duration_ns"] is None
        assert not record["invalid"] and trace_file.review(result) == trace_file.review(baseline)


def test_missing_incomplete_reversed_and_measured_zero_are_distinct():
    last = str(2**64 - 1)
    records = load(otlp(span(1), dict(span(2, 1), startTimeUnixNano=3), dict(span(3, 1), endTimeUnixNano=4),
                        timed(span(4, 1), 6, 5), timed(span(5, 1), last, last)))["records"]
    assert [(r["duration_ns"], r["timing_invalid"]) for r in records] == [
        (None, False), (None, True), (None, True), (None, True), (0, False)]
    assert all(r["siblings_start_ns"] is None for r in records)


@pytest.mark.parametrize("start,end", [(9, 13), (12, 21)])
def test_outside_parent_preserves_link_and_individual_duration(start, end):
    child = timed(span(2, 1, prefixwise__reply_ns=9), start, end)
    record = load(otlp(timed(span(1), 10, 20), child))["records"][1]
    assert record["parent"] == 0 and record["duration_ns"] == end - start
    assert record["siblings_start_ns"] is record["reply_ns"] is None


def test_unjoined_children_never_acquire_offsets():
    child = timed(span(2, 1, prefixwise__reply_ns=7), 11, 15)
    root = timed(span(1), 10, 20)
    for spans in ((child,), (child, root, root), (child, dict(root, parentSpanId=child["spanId"]))):
        record = load(otlp(*spans))["records"][0]
        assert record["duration_ns"] == 4
        assert record["parent"] is record["siblings_start_ns"] is record["reply_ns"] is None
    with pytest.raises(trace_file.TraceFileError, match="organization labels differ"):
        load(otlp(root, resource={"org": "one"}), otlp(child, resource={"org": "two"}))


@pytest.mark.parametrize("value", [{"intValue": v} for v in (True, -1, 4, 11, 5.0, "05", "-0", "9" * 40)] +
                         [{"boolValue": True}, {"stringValue": "5"}, {"doubleValue": 5.0}])
def test_reply_requires_explicit_integer_between_child_end_and_parent_end(value):
    child = timed(span(2, 1), 12, 15)
    child["attributes"].append({"key": "prefixwise.reply_ns", "value": value})
    record = load(otlp(timed(span(1), 10, 20), child))["records"][1]
    assert record["siblings_start_ns"] == 2 and record["reply_ns"] is None


def test_only_nonfailed_embedding_boolean_outcomes():
    def embedding(i, value):
        return span(i, 1, gen_ai__operation__name="embeddings", prefixwise__correct=value)

    records = load(otlp(chat(1, prefixwise__correct=True), embedding(2, True), embedding(3, False),
                        embedding(4, 1), embedding(5, "true"), dict(embedding(6, True), status={"code": 2}),
                        span(7, 1, gen_ai__operation__name="embeddings")))["records"]
    assert [r["correct"] for r in records] == [None, True, False, None, None, None, None]


def test_ledger_positive_upstream_latency_only_on_success():
    docs = [row(i, latency_ms=value) for i, value in enumerate([None, 0, 0.000001, 1.2567891, 10])]
    docs.append(row(5, status=503, latency_ms=42))
    records = load(*docs)["records"]
    assert [r["duration_ns"] for r in records] == [None, None, 1, 1_256_789, 10_000_000, None]
    assert not any(r["timing_invalid"] for r in records)
    for invalid in (True, False, "3", -1, 1e300, 10**100, [], {}):
        record = load(dict(row(), latency_ms=invalid))["records"][0]
        assert record["timing_invalid"] and record["duration_ns"] is None and not record["invalid"]
