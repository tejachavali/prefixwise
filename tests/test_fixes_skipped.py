"""X-Prefixwise-Fixes-Skipped (#393): every fix that is on and left a request as it was is named, with why.
Each fix that is on is in exactly one of X-Prefixwise-Fixes and X-Prefixwise-Fixes-Skipped."""

import json

from test_asgi import FakeEngine, call, openai_payload
from test_proxy import FakeUpstream, OPENAI_STREAM, post, run_proxy, stream

from prefixwise.asgi import PrefixwiseMiddleware
from prefixwise.fixes import canonical_tools
from prefixwise.proxy import PrefixwiseProxy

BIG = "x" * 8000  # about 2,000 tokens: above every Anthropic minimum
TOOLS = [{"name": "b", "input_schema": {"type": "object"}}, {"name": "a", "input_schema": {"type": "object"}}]
ALL = ("canonical_tools", "auto_breakpoints", "cache_key")


def claude(n=0, **extra):
    msgs = [{"role": "user", "content": "q"}]
    for i in range(n):
        msgs += [{"role": "assistant", "content": f"a{i}"}, {"role": "user", "content": f"q{i + 1}"}]
    return {"model": "claude-sonnet-5", "max_tokens": 8, "session_id": "s", "system": BIG, "messages": msgs, **extra}


def gpt(**extra):
    return {"model": "gpt-5.6", "messages": [{"role": "system", "content": BIG}, {"role": "user", "content": "q"}],
            **extra}


def judged(p, provider, body, headers=None):
    r, _ = p.handle(provider, body, headers)
    assert set(r["fixes_applied"]).isdisjoint(r["fixes_skipped"])
    assert set(r["fixes_applied"]) | set(r["fixes_skipped"]) == set(p.fixes)  # each fix that is on, once
    return r["fixes_skipped"]


def test_each_fix_that_is_on_and_not_applied_says_why():
    p = PrefixwiseProxy(mock=True, fixes=list(ALL))
    assert judged(p, "anthropic", claude(0)) == {"canonical_tools": "no_tools", "auto_breakpoints": "prefix_not_seen",
                                                 "cache_key": "other_provider"}
    assert "auto_breakpoints" not in judged(p, "anthropic", claude(1))  # seen within the TTL: placed
    assert judged(p, "anthropic", claude(0, session_id="t", tools=canonical_tools(TOOLS)))["canonical_tools"] \
        == "already_canonical"
    assert "canonical_tools" not in judged(p, "anthropic", claude(1, session_id="t", tools=TOOLS))  # sorted: applied
    own = claude(1)
    own["messages"][0] = {"role": "user", "content": [{"type": "text", "text": "q", "cache_control": {"type": "ephemeral"}}]}
    assert judged(p, "anthropic", own)["auto_breakpoints"] == "client_markers"
    assert judged(p, "anthropic", {**claude(0), "system": None})["auto_breakpoints"] == "no_prefix"
    for n in range(2):  # a clock in the system prompt: seen only with it masked
        got = judged(p, "anthropic", claude(n, session_id="v", system=BIG + f" now 2026-12-20T10:0{n}:00Z"))
    assert got["auto_breakpoints"] == "prefix_volatile"
    for n in range(2):
        got = judged(p, "anthropic", claude(n, session_id="short", system="short"))
    assert got["auto_breakpoints"] == "below_minimum"
    # cache_key: OpenAI's own models, a conversation id, never over the client's key
    session = {"x-prefixwise-session-id": "alice"}
    assert judged(p, "openai", gpt(), session) == {"canonical_tools": "no_tools", "auto_breakpoints": "other_provider"}
    assert judged(p, "openai", gpt(prompt_cache_key="mine"), session)["cache_key"] == "client_key"
    assert judged(p, "openai", gpt())["cache_key"] == "no_session"
    assert judged(p, "openai", gpt(model="deepseek-chat"), session)["cache_key"] == "other_provider"


def test_no_fix_on_a_thread_or_a_request_forwarded_as_received():
    p = PrefixwiseProxy(mock=True, fixes=list(ALL))
    for kw, body, why in (({}, claude(0, tools=TOOLS, thread={"type": "create"}), "thread"),
                          ({"as_received": True}, claude(0, tools=TOOLS), "as_received")):
        ctx = p.prepare("anthropic", body, **kw)
        p.response_started(ctx)
        assert ctx["fixes_applied"] == [] and ctx["fixes_skipped"] == dict.fromkeys(ALL, why)


def test_a_fix_the_upstream_refused_is_skipped_as_rejected():
    p = PrefixwiseProxy(mock=True, fixes=["auto_breakpoints"])
    real = p._forward

    def refuse_markers(provider, body, *a, **k):
        if "cache_control" in json.dumps(body):
            return 400, {"type": "error", "error": {"type": "invalid_request_error", "message": "cache_control"}}
        return real(provider, body, *a, **k)

    p._forward = refuse_markers
    p.handle("anthropic", claude(0))
    for n in (1, 2, 3):  # resent without the markers; after twice they are no longer placed
        assert judged(p, "anthropic", claude(n)) == {"auto_breakpoints": "rejected"}


def test_the_header_on_a_response_a_stream_and_an_upstream_error():
    up = FakeUpstream(payload=openai_payload())
    proxy, server, port = run_proxy(upstream_url=up.url, fixes=["canonical_tools", "auto_breakpoints"])
    try:
        fns = [{"type": "function", "function": {"name": n}} for n in "ba"]
        _, _, headers = post(port, "/v1/chat/completions", gpt(tools=canonical_tools(fns)))
        assert headers["X-Prefixwise-Fixes-Skipped"] == "canonical_tools=already_canonical,auto_breakpoints=other_provider"
        _, _, headers = post(port, "/v1/chat/completions", gpt(tools=fns))
        assert headers["X-Prefixwise-Fixes"] == "canonical_tools"
        assert headers["X-Prefixwise-Fixes-Skipped"] == "auto_breakpoints=other_provider"
        up.status, up.payload = 400, {"error": {"type": "invalid_request_error", "message": "no"}}
        status, _, headers = post(port, "/v1/chat/completions", gpt())
        assert status == 400 and headers["X-Prefixwise-Fixes-Skipped"].startswith("canonical_tools=no_tools")
        up.status, up.stream_lines = 200, OPENAI_STREAM
        _, _, headers = stream(port, "/v1/chat/completions", gpt(stream=True))
        assert headers["X-Prefixwise-Fixes-Skipped"] == "canonical_tools=no_tools,auto_breakpoints=other_provider"
    finally:
        server.shutdown()
        proxy.close()


def test_the_header_from_the_asgi_middleware():
    mw = PrefixwiseMiddleware(FakeEngine([("json", openai_payload())]), ledger=":memory:", fixes="canonical_tools")
    try:
        status, headers, _, _ = call(mw, "POST", "/v1/chat/completions", gpt())
        assert status == 200 and headers["x-prefixwise-fixes-skipped"] == "canonical_tools=no_tools"
    finally:
        mw.proxy.close()
