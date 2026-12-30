"""Synthetic OpenInference spans and native count validation."""

import json

import pytest

from prefixwise import trace_file as trace
from prefixwise.classifier import NO_CACHED_COUNT


@pytest.mark.parametrize("prompt,cached,evidence", [(None, 5, None), (12, None, None), (12, 0, NO_CACHED_COUNT)])
def test_positive_claim_needs_both_measured_counts(prompt, cached, evidence):
    row = trace._record("unknown", "cache", "observed", False)
    trace._facts(row, "system_edit", False, prompt, cached, 5, None, evidence)
    assert row["invalid"]


def test_model_switch_is_not_a_nonlegitimate_miss_and_measured_zero_is_valid():
    row = trace._record("unknown", "cache", "observed", False)
    trace._facts(row, "model_switch", False, 20, 0, 0, None, None)
    assert row["invalid"]
    row = trace._record("unknown", "cache", "observed", False)
    trace._facts(row, "system_edit", False, 20, 0, 10, None, None)
    assert not row["invalid"]


def attr(key, value):
    if isinstance(value, str):
        value = {"stringValue": value}
    elif type(value) is int:
        value = {"intValue": str(value)}
    return {"key": key, "value": value}


def span(i, kind, *attrs, parent=None):
    row = dict(traceId="a" * 32, spanId=f"{i:016x}", name="hidden text", startTimeUnixNano=str(100 + i),
               endTimeUnixNano=str(200 - i), attributes=[attr("openinference.span.kind", kind), *attrs])
    if parent:
        row["parentSpanId"] = f"{parent:016x}"
    return row


def raw(*rows):
    return json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": rows}]}]}).encode()


def read(*rows):
    from prefixwise.export_readers import load_bytes
    return load_bytes(raw(*rows), format="openinference")


def test_observations_have_links_clocks_names_and_tristate_failure_but_no_payload_or_verdict():
    child = span(2, "LLM", attr("llm.model_name", "example-model"), attr("input.value", "hidden text"),
                 attr("llm.token_count.prompt", 100), attr("llm.token_count.prompt_details.cache_read", 0),
                 attr("llm.token_count.completion", 20), attr("llm.token_count.total", 120),
                 attr("prefixwise.cache.cause", "system_edit"), attr("prefixwise.cache.avoidable_tokens", 80),
                 attr("prefixwise.cache.legit", {"boolValue": False}), parent=1)
    child["status"] = {"code": 1}
    tool = span(3, "TOOL", attr("tool.name", "hidden text"), attr("error.type", "hidden text"), parent=1)
    result = read(child, span(1, "CHAIN"), tool)
    model, root, call = result["records"]
    assert model["parent"] == call["parent"] == 1 and root["parent"] is None
    assert model["duration_ns"] == 96 and model["siblings_start_ns"] == 1
    assert model["model"] == "example-model" and model["operation"] == "model_call"
    assert (model["prompt_tokens"], model["cached_tokens"], model["output_tokens"], model["total_tokens"]) == (100, 0, 20, 120)
    assert model["failed"] is False and call["failed"] is True and root["failed"] is None
    assert call["tool"] == "tool 1" and "hidden text" not in json.dumps(result)
    assert not model.keys() & {"cause", "legit", "avoidable_tokens"}


@pytest.mark.parametrize("claim", [1300, 2500])
def test_partial_usage_never_supplies_a_verdict(claim):
    model = span(1, "LLM", attr("llm.token_count.total", 1900), attr("llm.token_count.completion", 300),
                 attr("llm.token_count.prompt_details.cache_read", 1500), attr("prefixwise.cache.cause", "system_edit"),
                 attr("prefixwise.cache.avoidable_tokens", claim), attr("prefixwise.cache.legit", {"boolValue": False}),
                 attr("prefixwise.provider", {"boolValue": False}), attr("llm.avoidable_tokens", claim))
    row, = read(model)["records"]
    assert row["prompt_tokens"] is None and row["cached_tokens"] == 1500 and row["output_tokens"] == 300
    assert not row.keys() & {"cause", "legit", "avoidable_tokens"}
    model["attributes"].append(attr("llm.token_count.prompt_details.cache_write", 101))
    with pytest.raises(trace.TraceFileError):
        read(model)


@pytest.mark.parametrize("bad", [{"boolValue": False}, {"arrayValue": {}}, {}, "", "   "])
def test_malformed_error_is_not_failure(bad):
    row = span(1, "TOOL", attr("error.type", bad))
    row["status"] = {"code": 1}
    with pytest.raises(trace.TraceFileError):
        read(row)


def test_no_guess_from_custom_attributes_or_cache_creation():
    row, = read(span(1, "CHAIN", attr("prefixwise.provider", "hidden text"), attr("gen_ai.operation.name", "chat"),
                     attr("prefixwise.cache.cause", "first_write")))["records"]
    assert row["kind"] == "CHAIN" and row["model"] is row["failed"] is None
    row, = read(span(1, "LLM", attr("llm.token_count.prompt_details.cache_write", 5)))["records"]
    assert row["cache_write_tokens"] == 5 and row["cached_tokens"] is None
