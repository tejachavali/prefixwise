"""Only the measurements a synthetic export supplies, separate from cache findings."""

import json

import pytest

from prefixwise import execution, registry, trace_file
from test_inspect import MARK, chat, otlp, row, span, verdict
from test_registry import register
from test_trace_measurements import load


def server(n, **attrs):
    return dict(span(n, trace=n, **attrs), kind=2)


def observed(*docs):
    return execution.analyze(load(*docs))["observations"]


def test_grades_are_per_embedding_and_process_cpu_is_per_server_root(tmp_path):
    def embed(n, grade):
        return span(n, 1, gen_ai__operation__name="embeddings", prefixwise__correct=grade)

    doc = otlp(server(1, prefixwise__process_cpu_ns=0, prefixwise__correct=True),
               embed(2, True), embed(3, False), embed(4, "true"), dict(embed(5, True), status={"code": 2}),
               dict(embed(6, True), droppedAttributesCount=1),
               dict(span(7, 1, prefixwise__process_cpu_ns=999), kind=2),
               dict(server(8, prefixwise__process_cpu_ns=3000000), kind="SPAN_KIND_SERVER"),
               server(9), dict(server(10, prefixwise__process_cpu_ns=999), status={"code": 2}))
    path = register(tmp_path, doc)
    for view in ("observe", "diagnose"):
        report = registry.app_report(tmp_path, "sample", view)
        assert report["observations"] == {
            "embedding_grades": {"true": 1, "graded": 2, "records": 5},
            "process_cpu_ns": {"samples": 2, "server_roots": 4, "p50": 0, "p95": 3000000, "p99": 3000000}}
        text = registry.render(view, report, False)
        assert "1 of 2 graded embedding spans (5 total)" in text and "not task success" in text
        assert "Process CPU: p50 0 ms, p95 3 ms (2 of 4 server roots)" in text
        assert MARK not in text and not report.get("findings")
    assert "observations" not in trace_file.inspect_file(str(path))
    for view in ("describe", "doctor"):
        text = registry.render(view, registry.app_report(tmp_path, "sample", view), False)
        assert "Calls reviewed for prompt caching: 0" in text


@pytest.mark.parametrize("value", [None, -1, 2**63, True, "20", 1.2])
def test_no_cpu_from_missing_or_malformed_values(value):
    assert observed(otlp(server(1, prefixwise__process_cpu_ns=value))) == {}
    assert observed(otlp(server(1))) == {}


def test_ambiguous_links_cannot_support_counts():
    root = server(1, prefixwise__process_cpu_ns=100)
    child = span(2, 1, gen_ai__operation__name="embeddings", prefixwise__correct=True)
    for extra in (child, server(1), span(3, 4)):
        assert observed(otlp(root, child, extra)) == {}
    assert observed(row(1, cost=1), row(1, cost=1)) == {}


def test_only_explicit_verdict_flags_and_price_coverage(tmp_path):
    docs = [row(1, cause="retry_replay", secondary_causes="retry_replay", cost=0),
            row(2, secondary_causes="history_edit,retry_replay", cost=123.456),
            row(3, secondary_causes="not_retry_replay", cost=-1), dict(row(4), cost=True),
            row(5, cost=22, status=500), row(6, cached_tokens=9999, cost=22), row(7)]
    register(tmp_path, *docs)
    report = registry.app_report(tmp_path, "sample", "diagnose")
    assert report["observations"] == {"retry_replay": {"flagged": 2, "judged": 5},
                                      "pricing": {"priced": 2, "eligible": 5}}
    text = registry.render("diagnose", report, False)
    assert "Recorded cost on 2 of 5" in text and "Retry/replay flagged on 2 of 5" in text
    assert "123.456" not in text + json.dumps(report) + json.dumps(load(*docs))


def test_otlp_only_native_array_and_double_on_innermost_call():
    secondary = {"values": [{"stringValue": "retry_replay"}, {"stringValue": MARK}]}
    call = chat(2, 1, prefixwise__cache__secondary_causes=secondary, **verdict("history_edit"))
    call["attributes"].append({"key": "prefixwise.cost_usd", "value": {"doubleValue": 123.456}})
    doc = otlp(chat(1, **verdict("retry_replay")), call)
    assert observed(doc) == {"retry_replay": {"flagged": 1, "judged": 1}, "pricing": {"priced": 1, "eligible": 1}}
    assert all(s not in json.dumps(load(doc)) for s in (MARK, "123.456"))
    secondary["values"].append({"intValue": "1"})
    call["attributes"][-1]["value"] = {"stringValue": "1"}
    assert observed(doc) == {}


@pytest.mark.parametrize("n,ending", [(1, ""), (2, "s")])
def test_count_labels(tmp_path, n, ending):
    register(tmp_path, otlp(*(chat(i, trace=i) for i in range(1, n + 1))))
    report = registry.app_report(tmp_path, "sample")
    text = registry.render("observe", report, False)
    assert f"Workload: {n} span{ending}, {n} model operation{ending} " in text
    assert f"Prompt cache: {n} call{ending} reviewed" in text
