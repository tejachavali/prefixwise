"""X-Prefixwise-Dry-Run: would this request read the prompt cache? Answered before anything is sent, from
the previous turn of its own conversation, and leaving no trace: no upstream call, no ledger row, and the
real request that follows is judged exactly as it would have been without the dry run."""

import pytest
from test_proxy import FakeUpstream, post, run_proxy

from prefixwise.proxy import PrefixwiseProxy

BIG = "x" * 8000  # about 2,000 tokens: above every Anthropic minimum
TOOLS = [{"description": "d", "input_schema": {"properties": {}, "type": "object"}, "name": "a_tool"},
         {"description": "d", "input_schema": {"properties": {}, "type": "object"}, "name": "b_tool"}]


def _turn(n: int, system=BIG, marked=True, session="s", **extra) -> dict:
    msgs = [{"role": "user", "content": "q"}]
    for i in range(n):
        msgs += [{"role": "assistant", "content": f"a{i}"}, {"role": "user", "content": f"q{i + 1}"}]
    sys_block = {"type": "text", "text": system}
    if marked:
        sys_block["cache_control"] = {"type": "ephemeral"}
    return {"model": "claude-sonnet-5", "session_id": session, "system": [sys_block], "messages": msgs, **extra}


def _rows(p):
    with p.ledger.reader() as conn:
        return conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]


def test_first_turn_then_likely_hit_on_an_appended_turn():
    p = PrefixwiseProxy(mock=True)
    d = p.dry_run("anthropic", _turn(0))
    assert d["verdict"] == "first_turn" and d["cause"] == "first_write"
    p.handle("anthropic", _turn(0))
    d = p.dry_run("anthropic", _turn(1))
    assert d["verdict"] == "likely_hit" and d["cause"] == "none" and d["ttl_seconds"] == 300
    assert "not" in d["evidence"] or "unless" in d["evidence"]  # never stated as certain


def test_a_changed_timestamp_in_the_system_prompt_will_miss_from_there():
    p = PrefixwiseProxy(mock=True)
    p.handle("anthropic", _turn(0, system=BIG + " now 2026-12-06T10:00:00Z"))
    d = p.dry_run("anthropic", _turn(1, system=BIG + " now 2026-12-06T10:05:00Z"))
    assert d["verdict"] == "will_miss" and d["cause"] == "volatile_system" and d["first_changed"] == "system[0]"
    assert d["tokens_at_risk"] and d["tokens_at_risk"] > 1000
    assert d["cost_at_risk_usd"] is not None and d["cost_at_risk_usd"] > 0


def test_tools_reordered_and_tools_changed_are_told_apart():
    p = PrefixwiseProxy(mock=True)
    p.handle("anthropic", _turn(0, tools=TOOLS))
    assert p.dry_run("anthropic", _turn(1, tools=TOOLS[::-1]))["cause"] == "tool_catalog_change"
    reserialized = [{"name": t["name"], "input_schema": t["input_schema"], "description": t["description"]}
                    for t in TOOLS]  # the same tools, keys in another order
    d = p.dry_run("anthropic", _turn(1, tools=reserialized))
    assert d["verdict"] == "will_miss" and d["cause"] == "tool_reserialize" and d["first_changed"] == "tools[0]"


def test_with_tool_sorting_on_a_reordered_list_is_predicted_as_the_proxy_will_send_it():
    p = PrefixwiseProxy(mock=True, fixes=["canonical_tools"])
    p.handle("anthropic", _turn(0, tools=TOOLS[::-1]))
    assert p.dry_run("anthropic", _turn(1, tools=TOOLS))["verdict"] == "likely_hit"


def test_an_edited_earlier_message_will_miss():
    p = PrefixwiseProxy(mock=True)
    p.handle("anthropic", _turn(2))
    edited = _turn(3)
    edited["messages"][1] = {"role": "assistant", "content": "rewritten"}
    d = p.dry_run("anthropic", edited)
    assert d["verdict"] == "will_miss" and d["cause"] == "history_edit" and d["first_changed"].startswith("messages")


def test_anthropic_without_a_marker_will_miss_unless_the_proxy_places_markers():
    p = PrefixwiseProxy(mock=True)
    p.handle("anthropic", _turn(0, marked=False))
    assert p.dry_run("anthropic", _turn(1, marked=False))["cause"] == "breakpoint_misplaced"
    on = PrefixwiseProxy(mock=True, fixes=["auto_breakpoints"])
    on.handle("anthropic", _turn(0, marked=False))
    assert on.dry_run("anthropic", _turn(1, marked=False))["verdict"] == "likely_hit"


def test_a_prompt_parameter_change_will_miss():
    p = PrefixwiseProxy(mock=True)
    p.handle("anthropic", _turn(0, tool_choice={"type": "auto"}))
    d = p.dry_run("anthropic", _turn(1, tool_choice={"type": "any"}))
    assert d["verdict"] == "will_miss" and d["cause"] == "param_rendered" and "tool_choice" in d["evidence"]


def test_past_the_cache_lifetime_is_a_likely_miss(monkeypatch):
    import prefixwise.proxy as proxy_mod
    p = PrefixwiseProxy(mock=True)
    p.handle("anthropic", _turn(0))
    now = proxy_mod.time.time()
    monkeypatch.setattr(proxy_mod.time, "time", lambda: now + 900)
    d = p.dry_run("anthropic", _turn(1))
    assert d["verdict"] == "likely_miss" and d["cause"] == "ttl_expired" and d["age_seconds"] >= 899


def test_another_model_and_another_conversation_are_first_turns():
    p = PrefixwiseProxy(mock=True)
    p.handle("anthropic", _turn(0))
    d = p.dry_run("anthropic", {**_turn(1), "model": "claude-haiku-5-5"})
    assert d["verdict"] == "first_turn" and d["cause"] == "model_switch"
    assert p.dry_run("anthropic", _turn(0, session="other"))["cause"] == "first_write"


def test_openai_with_no_stated_lifetime_says_so():
    p = PrefixwiseProxy(mock=True)
    body = {"model": "gpt-5.6", "session_id": "c", "messages": [{"role": "system", "content": BIG},
                                                                  {"role": "user", "content": "hi"}]}
    p.handle("openai", body)
    d = p.dry_run("openai", {**body, "messages": body["messages"] + [{"role": "assistant", "content": "x"},
                                                                     {"role": "user", "content": "more"}]})
    assert d["verdict"] == "likely_hit" and d["ttl_seconds"] is None and "states no cache lifetime" in d["evidence"]


def test_a_dry_run_leaves_no_trace():
    """The real turn after a dry run gets the verdict and the evidence it gets with no dry run at all."""
    def run(with_dry_run: bool):
        p = PrefixwiseProxy(mock=True)
        p.handle("anthropic", _turn(0, system=BIG + " now 2026-12-06T10:00:00Z"))
        nxt = _turn(1, system=BIG + " now 2026-12-06T10:05:00Z")
        if with_dry_run:
            for _ in range(3):
                p.dry_run("anthropic", nxt)
                p.dry_run("anthropic", _turn(0, session="elsewhere"))
            assert _rows(p) == 1
        r, e = p.handle("anthropic", nxt)
        return r["cause"], e.evidence, e.gap_seconds is not None, _rows(p)
    assert run(True) == run(False)


def test_the_header_answers_on_the_proxy_without_calling_the_upstream():
    up = FakeUpstream(payload={"id": "x", "choices": [], "usage": {"prompt_tokens": 10}})
    proxy, server, port = run_proxy(upstream_url=up.url)
    try:
        status, body, headers = post(port, "/v1/chat/completions",
                                     {"model": "gpt-5.6", "messages": [{"role": "user", "content": "hi"}]},
                                     {"X-Prefixwise-Dry-Run": "1"})
        assert status == 200 and body["dry_run"] is True and body["verdict"] == "first_turn"
        assert up.requests == [] and _rows(proxy) == 0
        post(port, "/v1/chat/completions", {"model": "gpt-5.6", "messages": [{"role": "user", "content": "hi"}]})
        assert len(up.requests) == 1  # without the header, the request goes through as always
    finally:
        server.shutdown()
        up.server.shutdown()


@pytest.mark.parametrize("value", ["0", "", "no"])
def test_only_an_explicit_yes_is_a_dry_run(value):
    up = FakeUpstream(payload={"id": "x", "choices": [], "usage": {"prompt_tokens": 10}})
    proxy, server, port = run_proxy(upstream_url=up.url)
    try:
        post(port, "/v1/chat/completions", {"model": "gpt-5.6", "messages": [{"role": "user", "content": "hi"}]},
             {"X-Prefixwise-Dry-Run": value})
        assert len(up.requests) == 1
    finally:
        server.shutdown()
        up.server.shutdown()


def test_an_edge_with_a_remote_collector_says_it_cannot_tell():
    p = PrefixwiseProxy(mock=True)
    p.collector = type("Remote", (), {"remote": True})()
    d = p.dry_run("anthropic", _turn(0))
    assert d["verdict"] == "unknown" and "collector" in d["evidence"]


def test_a_responses_turn_that_continues_a_stored_response_is_not_guessed():
    p = PrefixwiseProxy(mock=True)
    d = p.dry_run("openai", {"model": "gpt-5.6", "previous_response_id": "resp_1", "input": "more"})
    assert d["verdict"] == "unknown" and "previous_response_id" in d["evidence"]
