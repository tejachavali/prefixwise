"""X-Prefixwise-Next-Turn (#377): when a session's next request is likely, from the idle gaps between its turns.

Opt-in (`serve --next-turn-hint`, PREFIXWISE_NEXT_TURN_HINT=1). The estimate is new: prefixwise.lifetime learns
how long a provider's cache lasts, not when a session comes back. These tests drive the proxy's clock, so every
gap is exact: each request is sent and answered at the same instant, and the next one comes N seconds later."""

import json
import types

import pytest

from prefixwise import cli
from prefixwise.asgi import PrefixwiseMiddleware
from prefixwise.lifetime import Observed
from prefixwise.next_turn import MIN_GAPS, Estimate, NextTurns, cache_state, median
from prefixwise.proxy import PrefixwiseProxy, make_handler, PrefixwiseHTTPServer

from test_asgi import FakeEngine, anthropic_payload, call
from test_proxy import post, start, stream

SYSTEM = "You are a careful coding agent. Follow the repository's conventions. " * 40

# An Anthropic Messages request as Claude Code sends it through a proxy: a marked system block, a session header.
ANTHROPIC = {"model": "claude-sonnet-5", "max_tokens": 64,
             "system": [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
             "messages": [{"role": "user", "content": "Fix the failing test in tests/test_parser.py"}]}
# The same with a 1-hour marker
ANTHROPIC_1H = {**ANTHROPIC, "system": [{"type": "text", "text": SYSTEM,
                                         "cache_control": {"type": "ephemeral", "ttl": "1h"}}]}
# An OpenAI Chat Completions request: no lifetime is stated (the default retention is not one number)
OPENAI = {"model": "gpt-5.6", "messages": [{"role": "system", "content": SYSTEM},
                                           {"role": "user", "content": "Fix the failing test"}]}
SESSION = {"X-Prefixwise-Session-Id": "fix-parser-17"}


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def time(self):
        return self.t


def serve(monkeypatch, on=True, **kw):
    monkeypatch.setenv("PREFIXWISE_NEXT_TURN_HINT", "1" if on else "")
    proxy = PrefixwiseProxy(**kw)  # mock upstream
    proxy.clock = Clock()
    server = PrefixwiseHTTPServer(("127.0.0.1", 0), make_handler(proxy))
    return proxy, server, start(server)


def turns(proxy, port, body, gaps, headers=SESSION, path="/v1/messages"):
    """One request, then one after each gap (seconds after the previous response ended): each response's headers."""
    out = [post(port, path, body, headers)[2]]
    for gap in gaps:
        proxy.clock.t += gap
        out.append(post(port, path, body, headers)[2])
    return out


# -- off by default ---------------------------------------------------------------------

def test_off_by_default_no_header_however_much_history(monkeypatch):
    proxy, server, port = serve(monkeypatch, on=False)
    try:
        assert proxy.next_turns is None
        hs = turns(proxy, port, ANTHROPIC, [10, 20, 30, 40, 50])
        assert all(h["X-Prefixwise-Cause"] for h in hs)  # the verdict is there, as always
        assert all("X-Prefixwise-Next-Turn" not in h for h in hs)
    finally:
        server.shutdown()


def test_the_serve_flag_turns_it_on_through_the_environment(monkeypatch):
    monkeypatch.delenv("PREFIXWISE_NEXT_TURN_HINT", raising=False)
    args = cli.build_parser().parse_args(["serve", "--next-turn-hint"])
    assert args.next_turn_hint is True
    assert cli.build_parser().parse_args(["serve"]).next_turn_hint is False
    cli._pass_headers(args)
    assert PrefixwiseProxy().next_turns is not None


# -- on, with enough history ------------------------------------------------------------

def test_on_with_three_gaps_the_median_and_the_stated_five_minutes(monkeypatch):
    proxy, server, port = serve(monkeypatch)
    try:
        hs = turns(proxy, port, ANTHROPIC, [10, 20, 90])
        # Two gaps after the third request: too little to claim anything. The fourth request's own gap is the third.
        assert ["X-Prefixwise-Next-Turn" in h for h in hs] == [False, False, False, True]
        # median of 10, 20, 90; Anthropic's stated 5 minutes, counted from this request's send: 0 + 20 <= 300
        assert hs[3]["X-Prefixwise-Next-Turn"] == "20; gaps=3; cache=alive"
        proxy.clock.t += 40
        h = post(port, "/v1/messages", ANTHROPIC, SESSION)[2]
        assert h["X-Prefixwise-Next-Turn"] == "30; gaps=4; cache=alive"  # median of 10, 20, 40, 90
    finally:
        server.shutdown()


def test_gaps_past_the_stated_lifetime_say_expired_and_a_1h_marker_says_alive(monkeypatch):
    proxy, server, port = serve(monkeypatch)
    try:
        hs = turns(proxy, port, ANTHROPIC, [400, 420, 450])
        assert hs[-1]["X-Prefixwise-Next-Turn"] == "420; gaps=3; cache=expired"  # 420 s > 300 s
        hs = turns(proxy, port, ANTHROPIC_1H, [400, 420, 450], headers={"X-Prefixwise-Session-Id": "long-1h"})
        assert hs[-1]["X-Prefixwise-Next-Turn"] == "420; gaps=3; cache=alive"  # within 3,600 s
    finally:
        server.shutdown()


def test_no_stated_lifetime_and_nothing_learned_is_unknown(monkeypatch):
    proxy, server, port = serve(monkeypatch)
    try:
        hs = turns(proxy, port, OPENAI, [5, 6, 7], path="/v1/chat/completions")
        assert hs[-1]["X-Prefixwise-Next-Turn"] == "6; gaps=3; cache=unknown"
    finally:
        server.shutdown()


def test_no_stated_lifetime_uses_what_the_ledger_has_seen(monkeypatch):
    proxy, server, port = serve(monkeypatch)
    try:
        for _ in range(5):  # five hits after 600 s idle, five cold reads after 1,800 s: alive up to 600, cold from 1,800
            proxy.collector.lifetimes.observe("openai", "gpt-5.6", 600.0, True)
            proxy.collector.lifetimes.observe("openai", "gpt-5.6", 1800.0, False)
        hs = turns(proxy, port, OPENAI, [100, 200, 300], path="/v1/chat/completions")
        assert hs[-1]["X-Prefixwise-Next-Turn"] == "200; gaps=3; cache=alive"
        # (The mock reads every unchanged prefix, so the collector learns hits from these turns too: a fixed window
        # here, to see the other side.)
        seen = Observed(alive_up_to=600.0, cold_from=1800.0, hits=5, colds=5)
        proxy.collector.lifetimes = types.SimpleNamespace(estimate=lambda provider, model: seen,
                                                          observe=lambda *a, **k: None)
        hs = turns(proxy, port, OPENAI, [2000, 2000, 2000], path="/v1/chat/completions",
                   headers={"X-Prefixwise-Session-Id": "slow"})
        assert hs[-1]["X-Prefixwise-Next-Turn"] == "2000; gaps=3; cache=expired"
    finally:
        server.shutdown()


def test_a_stream_carries_it_before_its_answer(monkeypatch):
    proxy, server, port = serve(monkeypatch)
    try:
        turns(proxy, port, ANTHROPIC, [10, 20])
        proxy.clock.t += 30
        _, raw, h = stream(port, "/v1/messages", {**ANTHROPIC, "stream": True}, SESSION)
        assert b"message_stop" in raw
        assert h["X-Prefixwise-Next-Turn"] == "20; gaps=3; cache=alive"
    finally:
        server.shutdown()


def test_the_vllm_middleware_reads_it_from_its_environment():
    eng = FakeEngine([("json", anthropic_payload(write=2000))] + [("json", anthropic_payload(read=2000, fresh=0))] * 3)
    mw = PrefixwiseMiddleware(eng, ledger=":memory:", engine=None, kv_events="", argv=[],
                              env={"PREFIXWISE_NEXT_TURN_HINT": "1"})
    mw._fake = eng
    mw.proxy.clock = Clock()
    hs = []
    for gap in (0, 12, 12, 30):
        mw.proxy.clock.t += gap
        hs.append(call(mw, "POST", "/v1/messages", ANTHROPIC, {"x-prefixwise-session-id": "s"})[1])
    assert [h.get("x-prefixwise-next-turn") for h in hs] == [None, None, None, "12; gaps=3; cache=alive"]
    off = PrefixwiseMiddleware(eng, ledger=":memory:", engine=None, kv_events="", argv=[], env={})
    assert off.proxy.next_turns is None


# -- too little history, or none that is the session's ----------------------------------

def test_too_little_history_no_header(monkeypatch):
    proxy, server, port = serve(monkeypatch)
    try:
        hs = turns(proxy, port, ANTHROPIC, [10] * (MIN_GAPS - 1))
        assert all("X-Prefixwise-Next-Turn" not in h for h in hs)
        # another session's history is not this one's
        h = post(port, "/v1/messages", ANTHROPIC, {"X-Prefixwise-Session-Id": "other"})[2]
        assert "X-Prefixwise-Next-Turn" not in h
    finally:
        server.shutdown()


def test_a_request_that_names_no_session_gets_none_on_a_shared_edge(monkeypatch):
    proxy, server, port = serve(monkeypatch)
    try:
        hs = turns(proxy, port, ANTHROPIC, [10, 20, 30, 40], headers={})  # every such request is "default"
        assert all("X-Prefixwise-Next-Turn" not in h for h in hs)
    finally:
        server.shutdown()


def test_behind_a_self_hosted_engine_the_cache_is_unknown():
    p = PrefixwiseProxy(upstream_url="http://unused", api_key="k", engine="vllm")
    p.next_turns, p.clock = NextTurns(), Clock()

    def fake(provider, body, request_id, session_id, client_headers, api="chat"):
        return 200, {"id": request_id, "usage": {"prompt_tokens": 4000, "completion_tokens": 1,
                                                 "prompt_tokens_details": {"cached_tokens": 3900}}}
    p._forward = fake
    results = []
    for gap in (0, 8, 8, 8):
        p.clock.t += gap
        results.append(p.handle("openai", dict(OPENAI), {"x-prefixwise-session-id": "s"})[0])
    assert [r.get("next_turn") for r in results] == [None, None, None, "8; gaps=3; cache=unknown"]


# -- the arithmetic ---------------------------------------------------------------------

def test_median_and_rounding():
    assert median([3, 1, 2]) == 2
    assert median([40, 10, 20, 90]) == 30  # the mean of the two middle values
    assert Estimate(20.5, 4).header() == "20; gaps=4; cache=unknown"  # round half to even, to the second
    assert Estimate(21.6, 4).header("alive") == "22; gaps=4; cache=alive"


def test_idle_gaps_only_from_the_latest_end_and_never_while_in_flight():
    nt = NextTurns()
    nt.sent("s", "r1", 0.0)
    nt.done("s", "r1", 5.0)
    nt.sent("s", "r2", 15.0)  # 10 s idle
    nt.sent("s", "r3", 16.0)  # r2 in flight: parallel, not a gap
    nt.done("s", "r2", 20.0)
    nt.done("s", "r3", 25.0)
    nt.sent("s", "r4", 27.0)  # 2 s after the latest end (r3's), not r2's
    nt.done("s", "r4", 28.0)
    assert nt.estimate("s") is None  # two gaps
    nt.sent("s", "r5", 31.0)  # 3 s
    assert nt.estimate("s") == Estimate(3.0, 3)  # median of 10, 2, 3
    nt.done("t", "x", 1.0)  # a session never sent through here keeps nothing
    assert nt.estimate("t") is None and "t" not in nt._sessions


def test_a_request_that_never_ended_stops_blocking_gaps_after_a_while():
    nt = NextTurns()
    nt.sent("s", "lost", 0.0)  # its end never reached us
    nt.done("s", "x", 0.0)
    nt.sent("s", "a", 10.0)  # in flight with "lost": not counted
    nt.done("s", "a", 10.0)
    nt.sent("s", "b", 1000.0)  # "lost" is past STALE_SECONDS: a gap again (990 s)
    assert list(nt._sessions["s"].gaps) == [990.0]


def test_sessions_are_bounded_least_recently_seen_first():
    nt = NextTurns(limit=2)
    for key in ("a", "b", "c"):
        nt.sent(key, "r", 0.0)
    assert list(nt._sessions) == ["b", "c"]


def test_cache_state_against_a_stated_or_an_observed_lifetime():
    est = Estimate(100.0, 3)
    # stated: the entry's age then is what has passed since this request's send, plus the gap
    assert cache_state(est, ttl=300, age_now=150) == "alive"
    assert cache_state(est, ttl=300, age_now=201) == "expired"
    # observed, in idle gaps: alive within alive_up_to, expired at cold_from or later, unknown between
    seen = Observed(alive_up_to=120.0, cold_from=600.0, hits=5, colds=5)
    assert cache_state(est, ttl=None, age_now=0, observed=seen) == "alive"
    assert cache_state(Estimate(300.0, 3), ttl=None, age_now=0, observed=seen) == "unknown"
    assert cache_state(Estimate(600.0, 3), ttl=None, age_now=0, observed=seen) == "expired"
    assert cache_state(est, ttl=None, age_now=0) == "unknown"
    assert cache_state(est, ttl=300, age_now=0, engine=True) == "unknown"  # an engine evicts by pressure
