"""Only synthetic ledger rows and OTLP JSON; nothing is sent."""

import json

import pytest

from prefixwise import generation
from prefixwise.trace_file import load_bytes


def _ledger(*rows):
    base = dict(api="chat", cause=None, prompt_tokens=2, cached_tokens=0, avoidable_tokens=0)
    raw = "\n".join(json.dumps({**base, "request_id": str(i), **row}) for i, row in enumerate(rows))
    return generation.summarize(load_bytes(raw.encode()))


def _span(i=1, op="chat", **fields):
    attrs = {"gen_ai.operation.name": {"stringValue": op}, **fields}
    return {"traceId": "a" * 32, "spanId": f"{i:016x}",
            "attributes": [{"key": k, "value": v} for k, v in attrs.items()]}


def _load(*spans):
    return load_bytes(json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}).encode())


def test_no_implicit_token_or_decode_time_from_first_byte_or_duration():
    assert not _ledger(dict(ttft_ms=33, time_to_first_token_ms=33, completion_start_time=1,
                            first_byte_ns=123, latency_ms=100, completion_tokens=4))
    span = _span(**{"gen_ai.response.time_to_first_chunk": {"doubleValue": 0.025},
                    "gen_ai.usage.output_tokens": {"intValue": "3"}})
    result = generation.summarize(_load(dict(span, startTimeUnixNano="1", endTimeUnixNano="50000001")))
    metrics = result["metrics"]
    assert metrics["first_chunk"]["p50"] == 25_000_000
    assert metrics["first_token"]["missing"] == metrics["decode"]["missing"] == 1
    assert not generation.findings(result) and not generation.findings({})


def test_otlp_innermost_generation_only_no_text_or_ids():
    outer = _span(**{"prefixwise.first_token_ns": {"intValue": "999"}})
    inner = _span(2, "text_completion", **{"prefixwise.first_token_ns": {"intValue": "4"},
                                         "prefixwise.queue_wait_ns": {"intValue": "0"},
                                         "prefixwise.decode_ns": {"intValue": "14"},
                                         "gen_ai.usage.output_tokens": {"intValue": "4"},
                                         "gen_ai.response.time_to_first_chunk": {"doubleValue": 1},
                                         "gen_ai.request.model": {"stringValue": "private-example"}})
    other = _span(3, "embeddings", **{"prefixwise.first_token_ns": {"intValue": "888"}})
    loaded = _load(outer, dict(inner, parentSpanId=outer["spanId"]), dict(other, parentSpanId=outer["spanId"]))
    result = generation.summarize(loaded)
    assert "private-example" not in str(loaded) and outer["traceId"] not in str(loaded)
    assert result["calls"] == 1 and result["excluded"] == 0
    metrics = result["metrics"]
    assert metrics["first_token"]["p50"] == 4 and metrics["first_chunk"]["p50"] == 10**9
    assert metrics["decode_per_token"]["p50"] == 5 and metrics["queue_wait"]["p50"] == 0
    assert "quality" in generation.findings(result)[0]["next"]
    inner["attributes"].append({"key": "gen_ai.request.choice.count", "value": {"intValue": "2"}})
    assert generation.summarize(_load(inner))["metrics"]["decode"]["invalid"] == 1


def test_use_paired_calls_not_differences_of_marginal_percentiles():
    result = _ledger(dict(first_token_ns=30, decode_ns=2), dict(first_token_ns=1, decode_ns=8),
                     dict(first_token_ns=12, decode_ns=12), dict(first_token_ns=42), dict(decode_ns=1))
    assert result["paired"] == {"first_token_longer": 1, "decode_longer": 1, "equal": 1}
    assert not generation.findings(result)
    assert "queue wait" in generation.findings(_ledger(dict(first_token_ns=30, decode_ns=2)))[0]["next"]
    assert "p99" in " ".join(generation.render(result, True))
    assert "p99" not in " ".join(generation.render(result, False))


def test_coverage_zero_nearest_rank_and_malformed_ledger_fields():
    result = _ledger(*(dict(queue_wait_ns=i) for i in reversed(range(100))), {}, dict(status=503, queue_wait_ns=7),
                     dict(latency_ms=-1, queue_wait_ns=1), *(dict(queue_wait_ns=x) for x in
                     (False, True, -1, 1.5, None, "secret-example", 2**63, [], {})))
    assert result["excluded"] == 2
    assert result["metrics"]["queue_wait"] == {"samples": 100, "p50": 49, "p95": 94, "p99": 98,
                                                "missing": 1, "invalid": 9}
    assert "secret-example" not in str(result)


def test_count_matches_first_to_last_interval_and_single_token_has_no_rate():
    result = _ledger(dict(decode_ns=0, completion_tokens=1), dict(decode_ns=100, completion_tokens=1),
                     dict(decode_ns=10, completion_tokens=0), dict(decode_ns=10),
                     dict(decode_ns=10, completion_tokens=True), dict(decode_ns=2**62 + 1, completion_tokens=2))
    assert result["metrics"]["decode"]["invalid"] == 2
    per_token = result["metrics"]["decode_per_token"]
    assert per_token["samples"] == 1 and per_token["p50"] == 2**62 + 1
    assert per_token["missing"] == 2 and per_token["invalid"] == 3


def test_contradictions_and_closed_attributes():
    result = _ledger(dict(queue_wait_ns=12, first_token_ns=10, first_chunk_ns=0),
                     dict(first_token_ns=600, decode_ns=401, latency_ms=0.001),
                     dict(queue_wait_ns=900, decode_ns=101, latency_ms=0.001),
                     dict(first_chunk_ns=101, latency_ms=0.0001))
    m = result["metrics"]
    assert m["queue_wait"]["invalid"] == m["first_token"]["invalid"] == m["decode"]["invalid"] == 2
    assert m["first_chunk"]["invalid"] == 1 and m["first_chunk"]["p50"] == 0
    assert not generation.findings(result)
    loaded = _load(_span(**{"prefixwise.first_token_ns": {"intValue": "001"},
                            "prefixwise.queue_wait_ns": {"stringValue": "private-example"},
                            "prefixwise.decode_ns": {"doubleValue": 1},
                            "gen_ai.response.time_to_first_chunk": {"intValue": "1"}}))
    assert "private-example" not in str(loaded)
    assert all(m["invalid"] == 1 for m in generation.summarize(loaded)["metrics"].values())


@pytest.mark.parametrize("x", [True, -1, "NaN", "1", 1e200, None])
def test_bad_chunk_does_not_lose_valid_generation_times(x):
    span = _span(**{"gen_ai.response.time_to_first_chunk": {"doubleValue": x},
                    "prefixwise.first_token_ns": {"intValue": "0"}})
    metrics = generation.summarize(_load(span))["metrics"]
    assert metrics["first_chunk"]["invalid"] == 1 and metrics["first_token"]["p50"] == 0


def test_unreliable_links_dropped_attributes_and_failure():
    span = _span(**{"prefixwise.queue_wait_ns": {"intValue": "5"}})
    assert not generation.summarize(_load(span, span))
    assert not generation.summarize(_load(dict(span, parentSpanId="b" * 16)))
    assert not _ledger(dict(request_id="a", queue_wait_ns=3), dict(request_id="a"))
    for flags in ({"droppedAttributesCount": 1}, {"status": {"code": 2}}):
        result = generation.summarize(_load({**span, **flags}))
        assert result["excluded"] == 1 and result["metrics"]["queue_wait"]["samples"] == 0


def test_zero_output_tokens_cannot_support_time_to_first_token():
    report = _ledger(dict(first_token_ns=20, completion_tokens=0))
    assert report["metrics"]["first_token"]["invalid"] == 1
    assert not generation.findings(report)
