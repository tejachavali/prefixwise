"""Synthetic OTLP: only explicit, isolated full-input equality counts."""

import json

import pytest

from prefixwise import repeated, trace_file
from prefixwise.execution import analyze


def _span(n, *, trace=None, parent=None, code=1, **changes):
    values = {"gen_ai.operation.name": "chat", "tenant.id": "opaque-tenant", "gen_ai.request.model": "opaque-model",
              "prefixwise.request_id": f"opaque-request-{n}", "prefixwise.exact_input": "a" * 64,
              "prefixwise.exact_scope": "b" * 64, **changes}
    kinds = {str: "stringValue", bool: "boolValue", int: "intValue", float: "doubleValue", dict: "arrayValue"}
    attrs = [{"key": key, "value": {kinds[type(v)]: v}} for key, v in values.items() if v is not None]
    span = {"traceId": f"{trace or n:032x}", "spanId": f"{n:016x}", "attributes": attrs, "status": {"code": code}}
    if parent:
        span["parentSpanId"] = f"{parent:016x}"
    return span


def _load(*spans):
    doc = {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}
    return trace_file.load_bytes(json.dumps(doc).encode())


def test_groups_count_excess_membership_in_any_order_without_exporting_labels():
    spans = [_span(1), _span(2, code="STATUS_CODE_OK"), _span(3), _span(4, **{"prefixwise.exact_input": "c" * 64})]
    for order in (spans, spans[::-1]):
        loaded = _load(*order)
        report = repeated.summarize(loaded)
        assert report == {"marked_calls": 4, "repeated_groups": 1, "additional_calls": 2}
        lines = repeated.render(report, True)
        assert "1 repeated group, 2 calls beyond one" in lines[0]
        public = json.dumps([loaded, report, lines])
        for label in ("opaque-", "a" * 64, "b" * 64, "c" * 64, spans[0]["traceId"], spans[0]["spanId"]):
            assert label not in public
        assert loaded["records"][0]["exact_group"] == 0
    assert repeated.summarize(_load(_span(5)))["additional_calls"] == 0


@pytest.mark.parametrize("key,other", [("prefixwise.exact_scope", "d" * 64), ("gen_ai.operation.name", "text_completion"),
                                        ("gen_ai.request.model", "other"), ("gen_ai.response.model.version", "v2"),
                                        ("gen_ai.provider.name", "other"), ("gen_ai.request.seed", 1),
                                        ("gen_ai.request.stream", True), ("gen_ai.request.temperature", 0.75)])
def test_mismatched_scope_or_reported_setting_separates_groups(key, other):
    first = {key: 0.5} if key == "gen_ai.request.temperature" else {}
    report = repeated.summarize(_load(_span(1, **first), _span(2, **{key: other})))
    assert report == {"marked_calls": 2, "repeated_groups": 0, "additional_calls": 0}


@pytest.mark.parametrize("key,value", [("prefixwise.exact_input", None), ("prefixwise.exact_input", "0" * 64),
                                       ("prefixwise.exact_scope", "A" * 64), ("prefixwise.exact_scope", False),
                                       ("prefixwise.exact_scope", "b" * 63), ("prefixwise.request_id", None),
                                       ("tenant.id", None), ("gen_ai.operation.name", "embeddings"),
                                       ("gen_ai.request.seed", True), ("gen_ai.request.stream", 1),
                                       ("gen_ai.request.temperature", "0.5"), ("http.request.resend_count", 1),
                                       ("gen_ai.usage.input_tokens", -1), ("error.type", "error")])
def test_partial_or_invalid_marks_never_match(key, value):
    attrs = {key: value, "session.id": "session", "prefixwise.block": "block", "gen_ai.usage.output_tokens": 5}
    assert repeated.summarize(_load(_span(1, **attrs), _span(2, **attrs))) == {}
    assert repeated.render({}, True) == []


def test_retry_flags_remain_visible_but_do_not_supply_exact_matches():
    verdict = {"prefixwise.cache.avoidable_tokens": 0, "prefixwise.cache.legit": False}
    primary = _span(1, **verdict, **{"prefixwise.cache.cause": "retry_replay"})
    secondary = _span(2, **verdict, **{"prefixwise.cache.cause": "unknown", "prefixwise.cache.secondary_causes": {
        "values": [{"stringValue": "retry_replay"}]}})
    loaded = _load(primary, secondary)
    assert repeated.summarize(loaded) == {}
    assert analyze(loaded)["observations"]["retry_replay"] == {"flagged": 2, "judged": 2}


def test_only_successful_innermost_calls_count():
    loaded = _load(_span(2, trace=1, parent=1), _span(1), _span(3, code=0), _span(4, code=2),
                   {**_span(5), "droppedAttributesCount": 1}, _span(6))
    assert repeated.summarize(loaded) == {"marked_calls": 2, "repeated_groups": 1, "additional_calls": 1}


def test_ambiguous_file_disables_comparisons_even_on_other_traces():
    for bad in (_span(3, parent=4), _span(3, **{"prefixwise.request_id": "opaque-request-1"}),
                _span(3, trace=1), {**_span(3), "traceId": f"{1:032x}", "spanId": f"{1:016x}"}):
        assert repeated.summarize(_load(_span(1), _span(2), bad)) == {}
    with pytest.raises(trace_file.TraceFileError, match="organization labels differ"):
        _load(_span(1), _span(2, **{"tenant.id": "different"}))
