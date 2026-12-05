"""Why an enabled fix left a request as it was (X-Prefixwise-Fixes-Skipped), and the schema-11 facts in
Prometheus and OpenTelemetry (a stream's time to its first event, the tag, the gateway's reported cost)."""

import json

import pytest
from test_proxy import post, run_proxy

from prefixwise.fixes import SKIP_REASONS, auto_breakpoints_declined
from prefixwise.ledger import LedgerEntry
from prefixwise.prom import Metrics
from prefixwise.proxy import PrefixwiseProxy, _skipped_header

BIG = "x" * 8000  # about 2,000 tokens: above every Anthropic minimum
# Already canonical: sorted by name, and every key sorted at every depth
TOOLS = [{"description": "d", "input_schema": {"properties": {}, "type": "object"}, "name": "a_tool"},
         {"description": "d", "input_schema": {"properties": {}, "type": "object"}, "name": "b_tool"}]


def _turn(n: int, system=BIG, session="s", **extra) -> dict:
    msgs = [{"role": "user", "content": "q"}]
    for i in range(n):
        msgs += [{"role": "assistant", "content": f"a{i}"}, {"role": "user", "content": f"q{i + 1}"}]
    return {"model": "claude-sonnet-5", "session_id": session, "system": system, "messages": msgs, **extra}


def _openai(**extra) -> dict:
    return {"model": "gpt-5.6", "messages": [{"role": "user", "content": "hi"}], **extra}


# -- the reasons ------------------------------------------------------------------------------------

def test_auto_breakpoints_says_why_it_places_nothing():
    marked = {"system": [{"type": "text", "text": BIG, "cache_control": {"type": "ephemeral"}}], "messages": []}
    assert auto_breakpoints_declined(marked) == "client_markers"
    assert auto_breakpoints_declined({"messages": []}) == "no_prefix"
    assert auto_breakpoints_declined({"system": "short", "messages": []}) == "below_minimum"
    assert auto_breakpoints_declined({"system": BIG, "messages": []}) is None


def test_auto_breakpoints_skips_a_prefix_not_seen_then_places_markers():
    p = PrefixwiseProxy(mock=True, fixes=["auto_breakpoints"])
    r, _ = p.handle("anthropic", _turn(0))
    assert r["fixes_applied"] == [] and r["fixes_skipped"] == {"auto_breakpoints": "prefix_not_seen"}
    r, _ = p.handle("anthropic", _turn(1))
    assert r["fixes_applied"] == ["auto_breakpoints"] and r["fixes_skipped"] == {}


def test_auto_breakpoints_skips_a_prefix_that_changes_every_turn():
    p = PrefixwiseProxy(mock=True, fixes=["auto_breakpoints"])
    p.handle("anthropic", _turn(0, system=BIG + " now 2026-11-09T19:00:00Z"))
    r, _ = p.handle("anthropic", _turn(1, system=BIG + " now 2026-11-09T19:01:00Z"))
    assert r["fixes_skipped"] == {"auto_breakpoints": "prefix_changes_every_turn"}


def test_auto_breakpoints_skips_a_prefix_older_than_the_cache_lifetime(monkeypatch):
    import prefixwise.proxy as proxy_mod
    p = PrefixwiseProxy(mock=True, fixes=["auto_breakpoints"])
    p.handle("anthropic", _turn(0))
    now = proxy_mod.time.time()
    monkeypatch.setattr(proxy_mod.time, "time", lambda: now + 3600)  # an hour later: past the 5-minute cache
    r, _ = p.handle("anthropic", _turn(1))
    assert r["fixes_skipped"] == {"auto_breakpoints": "prefix_expired"}


def test_auto_breakpoints_leaves_the_clients_own_markers_and_says_so():
    p = PrefixwiseProxy(mock=True, fixes=["auto_breakpoints"])
    own = _turn(0, system=[{"type": "text", "text": BIG, "cache_control": {"type": "ephemeral"}}])
    p.handle("anthropic", own)
    r, _ = p.handle("anthropic", {**own, "messages": _turn(1)["messages"]})
    assert r["fixes_skipped"] == {"auto_breakpoints": "client_markers"}


def test_each_fix_names_the_rule_off_its_own_provider():
    p = PrefixwiseProxy(mock=True, fixes=["auto_breakpoints", "canonical_tools", "cache_key"])
    r, _ = p.handle("openai", _openai(session_id="conv-1"))
    assert r["fixes_applied"] == ["cache_key"]
    assert r["fixes_skipped"] == {"auto_breakpoints": "not_anthropic", "canonical_tools": "no_tools"}
    r, _ = p.handle("anthropic", _turn(0, tools=TOOLS))  # already in order
    assert r["fixes_skipped"] == {"auto_breakpoints": "prefix_not_seen", "canonical_tools": "already_canonical",
                                  "cache_key": "not_openai"}
    r, _ = p.handle("anthropic", _turn(0, tools=TOOLS[::-1], session="s9"))  # sorted: applied, not skipped
    assert "canonical_tools" in r["fixes_applied"] and "canonical_tools" not in r["fixes_skipped"]


@pytest.mark.parametrize("body,reason", [
    (_openai(), "no_conversation_id"),
    (_openai(user="alice"), "user_id_only"),
    (_openai(session_id="c", prompt_cache_key="mine"), "client_key_set"),
    ({**_openai(session_id="c"), "model": "my-llama"}, "not_an_openai_model"),
])
def test_cache_key_names_why_it_was_not_sent(body, reason):
    p = PrefixwiseProxy(mock=True, fixes=["cache_key"])
    r, _ = p.handle("openai", body)
    assert r["fixes_applied"] == [] and r["fixes_skipped"] == {"cache_key": reason}


def test_no_fix_enabled_means_nothing_skipped():
    r, _ = PrefixwiseProxy(mock=True).handle("anthropic", _turn(0, tools=TOOLS))
    assert r["fixes_skipped"] == {}


def test_every_reason_the_proxy_can_give_is_explained():
    import re
    from pathlib import Path
    src = Path(__file__).resolve().parents[1] / "src" / "prefixwise"
    proxy, fixes = (src / "proxy.py").read_text(), (src / "fixes.py").read_text()
    declined = fixes[fixes.index("def auto_breakpoints_declined"):fixes.index("SKIP_REASONS = {")]
    named = set(re.findall(r'"([a-z_]+)"', proxy[proxy.index("skipped: dict[str, str]"):] + declined))
    given = {r for r in named if r in SKIP_REASONS}
    assert given == set(SKIP_REASONS)  # every reason documented is one the proxy gives, and the other way round


def test_the_header_reaches_the_client_in_a_fixed_order():
    assert _skipped_header({"cache_key": "not_openai", "auto_breakpoints": "prefix_not_seen"}) == \
        "auto_breakpoints=prefix_not_seen,cache_key=not_openai"
    proxy, server, port = run_proxy(fixes=["optimize"])
    try:
        _, _, headers = post(port, "/v1/messages", _turn(0, tools=TOOLS))
        assert headers["X-Prefixwise-Fixes-Skipped"] == \
            "auto_breakpoints=prefix_not_seen,canonical_tools=already_canonical"
        _, _, headers = post(port, "/v1/messages", _turn(1, tools=TOOLS))
        assert headers["X-Prefixwise-Fixes"] == "auto_breakpoints"
        assert headers["X-Prefixwise-Fixes-Skipped"] == "canonical_tools=already_canonical"
    finally:
        server.shutdown()


def test_a_stream_carries_the_header_before_its_answer():
    from test_fail_open import raw_post
    proxy, server, port = run_proxy(fixes=["cache_key"])
    try:
        raw = raw_post(port, "/v1/chat/completions", json.dumps(_openai(stream=True)).encode())
        head = raw.partition(b"\r\n\r\n")[0].decode().lower()
        assert "x-prefixwise-fixes-skipped: cache_key=no_conversation_id" in head
    finally:
        server.shutdown()


# -- Prometheus -------------------------------------------------------------------------------------

parser = pytest.importorskip("prometheus_client.parser")


def _entry(**kw):
    base = dict(session_id="s", agent_id="a", provider="anthropic", model="claude-haiku-5-5", cause="none",
                prompt_tokens=10_000, cached_tokens=9_000, avoidable_tokens=0, avoidable_cost=None)
    return LedgerEntry(**{**base, **kw})


def _sample(text, name, **labels):
    for fam in parser.text_string_to_metric_families(text):
        for s in fam.samples:
            if s.name == name and all(s.labels.get(k) == v for k, v in labels.items()):
                return s.value
    return None


def test_prometheus_has_the_first_event_histogram_by_hit_and_miss_and_the_reported_cost():
    m = Metrics()
    m.observe(_entry(ttft_ms=80, reported_cost=0.01))
    m.observe(_entry(ttft_ms=120))
    m.observe(_entry(cause="ttl_expired", cached_tokens=0, ttft_ms=1500, reported_cost=0.03))
    m.observe(_entry())  # not streamed: no first-event time
    m.observe(_entry(cause=None, status=529, error="overloaded", ttft_ms=50))  # a failure: no verdict, not timed
    text = m.render()
    name = "prefixwise_time_to_first_event_seconds"
    assert _sample(text, f"{name}_count", provider="anthropic", cache="hit") == 2
    assert _sample(text, f"{name}_count", provider="anthropic", cache="miss") == 1
    assert _sample(text, f"{name}_sum", cache="hit") == pytest.approx(0.2)
    assert _sample(text, f"{name}_bucket", cache="hit", le="0.1") == 1
    assert _sample(text, "prefixwise_reported_cost_usd_total", cause="none") == pytest.approx(0.01)
    assert _sample(text, "prefixwise_reported_cost_usd_total", cause="ttl_expired") == pytest.approx(0.03)


# -- OpenTelemetry ----------------------------------------------------------------------------------

def test_spans_carry_the_tag_the_first_event_time_and_the_reported_cost():
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from prefixwise.otel import Spans
    exporter = InMemorySpanExporter()
    if isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider):
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
    else:
        trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(exporter))
    spans = Spans("genai")
    e = _entry(request_id="r1", tag="exp-a", ttft_ms=412.5, reported_cost=0.0173, cost=0.02, stream=True)
    spans.export({"sent_at": 1.0, "body": {"model": "claude-haiku-5-5"}}, e, {})
    plain = _entry(request_id="r2")
    spans.export({"sent_at": 1.0, "body": {}}, plain, {})
    got = {s.attributes["prefixwise.request_id"]: s.attributes for s in exporter.get_finished_spans()}
    assert got["r1"]["prefixwise.tag"] == "exp-a"
    assert got["r1"]["prefixwise.time_to_first_event_ms"] == 412.5
    assert got["r1"]["prefixwise.reported_cost_usd"] == 0.0173 and got["r1"]["prefixwise.cost_usd"] == 0.02
    assert not {"prefixwise.tag", "prefixwise.time_to_first_event_ms", "prefixwise.reported_cost_usd"} & set(got["r2"])
