"""Every way in gives the same rows for the same traffic (#275).

Prefixwise is reached six ways: the proxy, `prefixwise.wrap` (the SDK recorder), the LiteLLM callback,
the ASGI middleware inside a self-hosted engine, `prefixwise import gateway`, and (with #178)
`POST /api/v1/observe`. They share one pipeline, and each must give the verdict the others give. Until
now only the import was checked against the proxy. Here the same generated traffic (two interleaved
conversations, random edits, random cache reads, gaps up to 400 s) goes through each way in, and the
ledgers are compared whole: every column but the row and request ids and the measured latencies.

The live ways in read the wall clock, so they run under a stand-in clock set to each event's times,
as the import's own checks do. Differences that are intended are listed in ALLOWED, with the reason,
so the list can only shrink and nothing differs silently.

Some turns of every traffic end on a tool's result, so what a request waited on (`waited_on`,
`tool:<name>`) is compared too, not only `message`. An edge that sends its records over HTTP to a
collector (`collector_url`) is one of the ways in, since what travels in the record is what it can drop.

Not covered here: `prefixwise.wrap`'s own patching of an SDK client and its stream tap. "recorder" below is
the recorder wrap hands each call to (`Recorder.record`), called directly with the call's body and
response; the patching is tested in tests/test_sdk.py. Gemini through wrap is the recorder too, as wrap
does not take Gemini clients.
"""

import contextlib
import datetime as _dt
import json
import random
import re

import pytest

from prefixwise.gateway_import import read_log, replay
from prefixwise.ledger import Ledger
from prefixwise.proxy import PrefixwiseProxy
from prefixwise.sdk import Recorder
from prefixwise.gateway_import import _Clock
from test_gateway_import import T0, _response
from test_invariants import MUTATIONS, _append_turn, _body

AGENT = "agent-x"


@contextlib.contextmanager
def _replay_clock(clock):
    """The stand-in clock as the wall clock of the proxy and the ledger modules, for a way in that reads the
    wall clock itself (the recorder, the LiteLLM callback, the middleware, an edge and its collector): a proxy
    made inside takes it as its own clock (PrefixwiseProxy.clock), as the import's replay does."""
    from prefixwise import ledger as ledger_mod
    from prefixwise import proxy as proxy_mod

    saved = proxy_mod.time, ledger_mod.time
    proxy_mod.time = ledger_mod.time = clock
    try:
        yield
    finally:
        proxy_mod.time, ledger_mod.time = saved
# Not compared: the row and request ids (random), what each way in measures of its own work, and the edge
# that recorded the row (schema 15), which names the way in by design (prefixwise-proxy, prefixwise-wrap,
# litellm, import-gateway, ...).
NOT_COMPARED = {"id", "request_id", "latency_ms", "overhead_ms", "edge"}
# Columns a way in is allowed to differ in, with the reason. Empty is the goal.
ALLOWED: dict[str, dict[str, str]] = {}


def _rows(path: str) -> list[dict]:
    led = Ledger(path)
    try:
        with led.reader() as conn:
            conn.row_factory = None
            cur = conn.execute("SELECT * FROM entries ORDER BY recorded_at, id")
            names = [d[0] for d in cur.description]
            return [{k: v for k, v in zip(names, r) if k not in NOT_COMPARED} for r in cur.fetchall()]
    finally:
        led.close()


def _waits_on_tools(rows: list[dict]) -> bool:
    """The traffic did reach a tool's result: what is compared includes waited_on = tool:<name>."""
    return any((r.get("waited_on") or "").startswith("tool:") for r in rows)


def _append_tool_turn(body, provider, i):
    """The next turn ending on a tool's result: the assistant calls a tool, and the request carries what
    it returned."""
    import copy

    b = copy.deepcopy(body)
    call_id, name = f"call_turn_{i}", ("grep", "read_file", "run_tests")[i % 3]
    if provider == "anthropic":
        b["messages"].append({"role": "assistant", "content": [
            {"type": "tool_use", "id": call_id, "name": name, "input": {"q": f"step {i}"}}]})
        b["messages"].append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call_id, "content": f"{name} output {i}. " * 20}]})
    else:
        b["messages"].append({"role": "assistant", "content": None, "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps({"q": f"step {i}"})}}]})
        b["messages"].append({"role": "tool", "tool_call_id": call_id, "content": f"{name} output {i}. " * 20})
    return b


def _traffic(seed, n_turns=10):
    """Two sessions interleaved, as tests/test_gateway_import.py makes them (a random change or plain growth
    each turn, random reads and gaps), with about half the turns, the first two always, ending on a tool's
    result rather than a user's message."""
    rng = random.Random(seed)
    provider = rng.choice(["anthropic", "openai"])
    traffic, t = [], T0
    bodies = {s: _body(rng, provider, rng.randint(2, 4), 2, "2026-11-12T09:00:00Z") for s in ("conv-a", "conv-b")}
    prompts = {s: 20_000 for s in bodies}
    for i in range(n_turns):
        s = rng.choice(list(bodies))
        tool = i < 2 or rng.random() < 0.5
        nxt = _append_tool_turn(bodies[s], provider, i) if tool else _append_turn(bodies[s])
        if rng.random() < 0.5:
            changed = rng.choice(MUTATIONS)(rng, nxt, provider)
            nxt = changed[0] if changed else nxt
        prompts[s] += 400
        read = rng.choice([0, prompts[s] // 2, prompts[s] - 400])
        t += rng.choice([2, 8, 30, 400])  # 400 s outlives a 5-minute cache
        traffic.append({"start": t, "end": t + 1.5, "provider": provider, "body": nxt,
                        "headers": {"x-prefixwise-session-id": s},
                        "response": _response(provider, i, prompts[s], read)})
        bodies[s] = nxt
        t += 1.5
    return traffic


def _session(e) -> str:
    return e["headers"]["x-prefixwise-session-id"]


def _headers(e) -> dict:
    return {**e["headers"], "x-prefixwise-agent-id": AGENT}


# -- the ways in -----------------------------------------------------------------------------------

def via_proxy(traffic, path, engine=""):
    clock = _Clock()
    with _replay_clock(clock):
        p = PrefixwiseProxy(ledger_path=path, mock=False, upstream_url="http://live.invalid",
                            engine=engine, kv_events="", fixes=(), otel="", collector_url="")
        for e in traffic:
            clock.now = e["start"]

            def fake(provider, body, request_id, session_id, client_headers, api="chat", e=e):
                clock.now = e["end"]
                return 200, e["response"]
            p._forward = fake
            p.handle(e["provider"], e["body"], _headers(e))
        p.close()


def via_collector(traffic, path):
    """An edge (a proxy with `collector_url`) sending each turn's record over HTTP to a collector in this
    process (`prefixwise collect`), which writes the ledger: the record's wire form, every column of it."""
    import threading
    import time

    from prefixwise.proxy import PrefixwiseHTTPServer, make_handler

    clock = _Clock()
    with _replay_clock(clock):
        coll = PrefixwiseProxy(ledger_path=path, mock=True, engine="", kv_events="", fixes=(), otel="", collector_url="")
        coll.collect_only = True
        srv = PrefixwiseHTTPServer(("127.0.0.1", 0), make_handler(coll))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        edge = PrefixwiseProxy(ledger_path=path + ".edge", mock=False, upstream_url="http://live.invalid", engine="",
                               kv_events="", fixes=(), otel="", collector_url=f"http://127.0.0.1:{srv.server_address[1]}")
        try:
            for n, e in enumerate(traffic, 1):
                clock.now = e["start"]

                def fake(provider, body, request_id, session_id, client_headers, api="chat", e=e):
                    clock.now = e["end"]
                    return 200, e["response"]
                edge._forward = fake
                edge.handle(e["provider"], e["body"], _headers(e))
                deadline = time.monotonic() + 10
                while coll.collector.stats["records"] < n:  # each record in, before the next call
                    assert time.monotonic() < deadline, f"record {n} never reached the collector"
                    time.sleep(0.01)
            edge.close()
            assert edge.collector.stats()["dropped"] == 0
        finally:
            srv.shutdown()
            coll.close()


def via_import(traffic, path, tmp_path, engine=None):
    log = tmp_path / (path.rsplit("/", 1)[-1] + ".jsonl")
    log.write_text("".join(json.dumps({"start_time": e["start"], "end_time": e["end"], "request": e["body"],
                                       "response": e["response"], "request_headers": _headers(e)}) + "\n"
                           for e in traffic))
    entries, bad = read_log(log)
    assert bad == 0
    replay(entries, path, engine=engine)


def via_recorder(traffic, path):
    """The recorder prefixwise.wrap hands a call to once it returns: at its end, with its latency."""
    clock = _Clock()
    with _replay_clock(clock):
        rec = Recorder(path, agent_id=AGENT)
        for e in traffic:
            clock.now = e["end"]
            rec.record(e["provider"], e["body"], e["response"], session_id=_session(e),
                       ended_at=e["end"], latency_ms=(e["end"] - e["start"]) * 1000)
        rec.close()


def _litellm_response(e) -> dict:
    """The response as LiteLLM hands it to a callback: OpenAI's shape, with Anthropic's usage converted
    by LiteLLM's own code."""
    r = e["response"]
    if e["provider"] != "anthropic":
        return r
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig
    usage = AnthropicConfig().calculate_usage(usage_object=r["usage"], reasoning_content=None)
    return {"id": r["id"], "object": "chat.completion", "model": r["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            "usage": usage.model_dump()}


def via_litellm(traffic, path, stream=False):
    """The LiteLLM callback, called as LiteLLM calls it: the body LiteLLM sent (complete_input_dict),
    LiteLLM's response object, and the call's start and end. On a stream LiteLLM hands the body to the
    call's pre-call hook only, not to its success event: the callback keeps it until then."""
    pytest.importorskip("litellm")
    from prefixwise.litellm_callback import PrefixwiseCallback

    clock = _Clock()
    with _replay_clock(clock):
        cb = PrefixwiseCallback(recorder=Recorder(path, agent_id="litellm"))
        for i, e in enumerate(traffic):
            body = e["body"]
            kwargs = {"model": f"{e['provider']}/{body['model']}", "messages": body.get("messages") or [],
                      "litellm_call_id": f"call-{i}", "call_type": "completion", "stream": stream,
                      "litellm_params": {"custom_llm_provider": e["provider"],
                                         "metadata": {"session_id": _session(e), "agent_id": AGENT}},
                      "additional_args": {"complete_input_dict": body}}
            clock.now = e["start"]
            cb.log_pre_api_call(kwargs["model"], kwargs["messages"], kwargs)
            if stream:
                assert f"call-{i}" in cb._stream_bodies  # kept for the success event
                kwargs = {**kwargs, "additional_args": {}}
            clock.now = e["end"]
            start, end = (_dt.datetime.fromtimestamp(t, _dt.timezone.utc) for t in (e["start"], e["end"]))
            cb.log_success_event(kwargs, _litellm_response(e), start, end)
            assert not cb._stream_bodies  # let go once recorded
        cb.recorder.close()


# -- the comparison ---------------------------------------------------------------------------------

def _compare(reference: list[dict], other: list[dict], allowed: dict) -> tuple[list[str], set]:
    """(what differs beyond what is allowed, the allowed columns that did differ). An entry of `allowed`
    is a reason, or (reason, test): then only a difference the test accepts, test(a, b), is allowed."""
    if len(reference) != len(other):
        return [f"{len(other)} rows, not {len(reference)}"], set()
    out, seen = [], set()
    for n, (a, b) in enumerate(zip(reference, other)):
        for k in a:
            if a[k] != b.get(k):
                rule = allowed.get(k)
                if rule is not None and (isinstance(rule, str) or rule[1](a[k], b.get(k))):
                    seen.add(k)
                else:
                    out.append(f"row {n} {k}: {a[k]!r} != {b.get(k)!r}")
    return out, seen


def _stale(allowed: dict, seen: set) -> list[str]:
    """An allowed difference that no longer happens: its entry is to be deleted."""
    return [f"{k} is allowed to differ but no longer does: delete its entry" for k in allowed if k not in seen]


def _differences(reference: list[dict], other: list[dict], allowed: dict) -> list[str]:
    """What differs outside the allowed columns; and an allowed column that no longer differs anywhere
    is reported too, so its entry is deleted once the difference is fixed."""
    out, seen = _compare(reference, other, allowed)
    return out + _stale(allowed, seen)


HOSTED = {"import": lambda t, p, tmp: via_import(t, p, tmp), "recorder": lambda t, p, tmp: via_recorder(t, p),
          "litellm": lambda t, p, tmp: via_litellm(t, p), "collector": lambda t, p, tmp: via_collector(t, p)}


@pytest.mark.parametrize("way", HOSTED)
@pytest.mark.parametrize("seed", range(12))
def test_every_way_in_gives_the_proxys_rows(way, seed, tmp_path):
    traffic = _traffic(seed, n_turns=10)
    via_proxy(traffic, str(tmp_path / "proxy.db"))
    HOSTED[way](traffic, str(tmp_path / f"{way}.db"), tmp_path)
    reference = _rows(str(tmp_path / "proxy.db"))
    assert _waits_on_tools(reference)
    diffs = _differences(reference, _rows(str(tmp_path / f"{way}.db")), ALLOWED.get(way, {}))
    assert not diffs, f"{way}, seed {seed}:\n" + "\n".join(diffs[:20])


def via_asgi(traffic, path):
    """The middleware inside a self-hosted engine's server (vLLM): an ASGI app standing in for the
    engine answers each request with the traffic's response, at the traffic's end time."""
    import asyncio

    from prefixwise.asgi import PrefixwiseMiddleware

    clock = _Clock()
    pending = []

    async def engine(scope, receive, send):
        while (await receive()).get("more_body"):
            pass
        if scope["method"] == "GET":  # the middleware's startup check of the engine
            data = b'{"version": "0.33.0"}'
        else:
            e = pending.pop(0)
            clock.now = e["end"]
            data = json.dumps(e["response"]).encode()
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(data)).encode())]})
        await send({"type": "http.response.body", "body": data})

    with _replay_clock(clock):
        mw = PrefixwiseMiddleware(engine, ledger=path, engine="vllm", kv_events="", argv=[], env={})
        for e in traffic:
            clock.now = e["start"]
            pending.append(e)
            raw = json.dumps(e["body"]).encode()
            route = "/v1/messages" if e["provider"] == "anthropic" else "/v1/chat/completions"
            scope = {"type": "http", "method": "POST", "path": route, "app": engine,
                     "headers": [(k.encode(), v.encode()) for k, v in _headers(e).items()]
                     + [(b"content-type", b"application/json"), (b"content-length", str(len(raw)).encode())]}
            sent = [{"type": "http.request", "body": raw, "more_body": False}]

            async def receive():
                return sent.pop(0) if sent else {"type": "http.disconnect"}

            async def send(message):
                pass
            asyncio.run(mw(scope, receive, send))
        mw.proxy.close()


ENGINE = {"import": lambda t, p, tmp: via_import(t, p, tmp, engine="vllm"), "asgi": lambda t, p, tmp: via_asgi(t, p)}


@pytest.mark.parametrize("way", ENGINE)
@pytest.mark.parametrize("seed", range(12))
def test_on_a_self_hosted_engine_every_way_in_gives_the_proxys_rows(way, seed, tmp_path):
    """Judged by a self-hosted engine's rules (vLLM), as the middleware always judges: the proxy and
    the import with --engine vllm give what the middleware gives."""
    traffic = _traffic(seed, n_turns=10)
    via_proxy(traffic, str(tmp_path / "proxy.db"), engine="vllm")
    ENGINE[way](traffic, str(tmp_path / f"{way}.db"), tmp_path)
    diffs = _differences(_rows(str(tmp_path / "proxy.db")), _rows(str(tmp_path / f"{way}.db")), ALLOWED.get(way, {}))
    assert not diffs, f"{way} (vllm), seed {seed}:\n" + "\n".join(diffs[:20])


# -- streamed calls ---------------------------------------------------------------------------------

def _streamed(traffic) -> list[dict]:
    """The same traffic, each call streamed (OpenAI asked for its usage chunk, as clients that want
    usage do)."""
    out = []
    for e in traffic:
        body = {**e["body"], "stream": True}
        if e["provider"] == "openai":
            body["stream_options"] = {"include_usage": True}
        out.append({**e, "body": body})
    return out


def _events(e) -> list[tuple]:
    """The response as the provider streams it: (event name or None, data)."""
    r, u = e["response"], e["response"]["usage"]
    if e["provider"] == "anthropic":
        start = {k: u[k] for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens") if k in u}
        return [("message_start", {"type": "message_start", "message": {
                    "id": r["id"], "type": "message", "role": "assistant", "model": r["model"], "content": [],
                    "stop_reason": None, "usage": {**start, "output_tokens": 1}}}),
                ("content_block_start", {"type": "content_block_start", "index": 0,
                                         "content_block": {"type": "text", "text": ""}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                         "delta": {"type": "text_delta", "text": "ok"}}),
                ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                                   "usage": {"output_tokens": u["output_tokens"]}}),
                ("message_stop", {"type": "message_stop"})]
    chunk = {"id": r["id"], "object": "chat.completion.chunk", "model": r["model"]}
    return [(None, {**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}}]}),
            (None, {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
            (None, {**chunk, "choices": [], "usage": u}),
            (None, "[DONE]")]


def _sse_lines(e) -> list[bytes]:
    out = []
    for name, data in _events(e):
        out.append((f"event: {name}\n" if name else "").encode()
                   + b"data: " + (data if isinstance(data, str) else json.dumps(data)).encode() + b"\n\n")
    return out


def _wait_for_rows(proxy, n: int, timeout: float = 10.0) -> None:
    import time
    deadline = time.monotonic() + timeout
    while proxy.ledger.summary()["requests"] + (proxy.ledger.summary()["failed_requests"] or 0) < n:
        assert time.monotonic() < deadline, f"row {n} was never recorded"
        time.sleep(0.01)


def via_proxy_streamed(traffic, path, engine=""):
    """Over HTTP, as a client streams through the proxy: an upstream that streams each response,
    moving the clock to the call's end before its last event."""
    import threading
    import urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from prefixwise.proxy import PrefixwiseHTTPServer, make_handler

    clock, pending = _Clock(), []

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            e = pending.pop(0)
            lines = _sse_lines(e)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i, line in enumerate(lines):
                if i == len(lines) - 1:
                    clock.now = e["end"]
                self.wfile.write(line)
                self.wfile.flush()

    up = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    with _replay_clock(clock):
        p = PrefixwiseProxy(ledger_path=path, mock=False, upstream_url=f"http://127.0.0.1:{up.server_address[1]}",
                            engine=engine, kv_events="", fixes=(), otel="", collector_url="")
        srv = PrefixwiseHTTPServer(("127.0.0.1", 0), make_handler(p))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            for n, e in enumerate(traffic, 1):
                clock.now = e["start"]
                pending.append(e)
                route = "/v1/messages" if e["provider"] == "anthropic" else "/v1/chat/completions"
                req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}{route}", method="POST",
                                             data=json.dumps(e["body"]).encode(),
                                             headers={"Content-Type": "application/json", **_headers(e)})
                with urllib.request.urlopen(req, timeout=10) as r:
                    r.read()
                _wait_for_rows(p, n)  # a stream is recorded after it ends: its row, before the next call
        finally:
            srv.shutdown()
            up.shutdown()
            p.close()


def via_recorder_streamed(traffic, path):
    """The recorder wrap hands a stream to: the call's assembled response, recorded at its end."""
    clock = _Clock()
    with _replay_clock(clock):
        rec = Recorder(path, agent_id=AGENT)
        for e in traffic:
            clock.now = e["end"]
            rec.record(e["provider"], e["body"], e["response"], session_id=_session(e), stream=True,
                       ended_at=e["end"], latency_ms=(e["end"] - e["start"]) * 1000)
        rec.close()


STREAMED = {"import": lambda t, p, tmp: via_import(t, p, tmp),
            "recorder": lambda t, p, tmp: via_recorder_streamed(t, p),
            "litellm": lambda t, p, tmp: via_litellm(t, p, stream=True)}


@pytest.mark.parametrize("way", STREAMED)
@pytest.mark.parametrize("seed", range(6))
def test_streamed_calls_give_the_proxys_rows(way, seed, tmp_path):
    traffic = _streamed(_traffic(seed, n_turns=10))
    via_proxy_streamed(traffic, str(tmp_path / "proxy.db"))
    STREAMED[way](traffic, str(tmp_path / f"{way}.db"), tmp_path)
    diffs = _differences(_rows(str(tmp_path / "proxy.db")), _rows(str(tmp_path / f"{way}.db")),
                         STREAMED_ALLOWED.get(way, {}))
    assert not diffs, f"{way} (streamed), seed {seed}:\n" + "\n".join(diffs[:20])


STREAMED_ALLOWED: dict[str, dict[str, str]] = {
    # The replay leaves the stream fields out of what it prepares, and so marked every imported row as not
    # streamed; verdicts and counts are the proxy's. Fixed on its own in #283: delete this entry once that
    # is merged (the test then says so).
    "import": {"stream": "the import did not record whether a logged call was streamed"},
}


def via_asgi_streamed(traffic, path):
    """The middleware with the engine streaming each response."""
    import asyncio

    from prefixwise.asgi import PrefixwiseMiddleware

    clock, pending = _Clock(), []

    async def engine(scope, receive, send):
        while (await receive()).get("more_body"):
            pass
        if scope["method"] == "GET":
            data = b'{"version": "0.33.0"}'
            await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": data})
            return
        e = pending.pop(0)
        lines = _sse_lines(e)
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
        for i, line in enumerate(lines):
            if i == len(lines) - 1:
                clock.now = e["end"]
            await send({"type": "http.response.body", "body": line, "more_body": i < len(lines) - 1})

    with _replay_clock(clock):
        mw = PrefixwiseMiddleware(engine, ledger=path, engine="vllm", kv_events="", argv=[], env={})
        for e in traffic:
            clock.now = e["start"]
            pending.append(e)
            raw = json.dumps(e["body"]).encode()
            route = "/v1/messages" if e["provider"] == "anthropic" else "/v1/chat/completions"
            scope = {"type": "http", "method": "POST", "path": route, "app": engine,
                     "headers": [(k.encode(), v.encode()) for k, v in _headers(e).items()]
                     + [(b"content-type", b"application/json"), (b"content-length", str(len(raw)).encode())]}
            sent = [{"type": "http.request", "body": raw, "more_body": False}]

            async def receive():
                return sent.pop(0) if sent else {"type": "http.disconnect"}

            async def send(message):
                pass
            asyncio.run(mw(scope, receive, send))
        mw.proxy.close()


@pytest.mark.parametrize("seed", range(6))
def test_streamed_on_a_self_hosted_engine_the_middleware_gives_the_proxys_rows(seed, tmp_path):
    traffic = _streamed(_traffic(seed, n_turns=10))
    via_proxy_streamed(traffic, str(tmp_path / "proxy.db"), engine="vllm")
    via_asgi_streamed(traffic, str(tmp_path / "asgi.db"))
    diffs = _differences(_rows(str(tmp_path / "proxy.db")), _rows(str(tmp_path / "asgi.db")), {})
    assert not diffs, f"asgi (vllm, streamed), seed {seed}:\n" + "\n".join(diffs[:20])


# -- Amazon Bedrock (Converse) ----------------------------------------------------------------------
# Claude on Bedrock comes in through LiteLLM or through prefixwise.wrap on a boto3 client; both judge it by
# Anthropic's rules. Real LiteLLM makes each call (OpenAI-format messages with cache_control, translated by
# LiteLLM to Converse) against a stand-in for Bedrock, which keeps the Converse body LiteLLM put on the
# wire; wrap is then given exactly that body. Only the times the callback is handed are the traffic's own
# (LiteLLM stamps the wall clock). wrap times a call with perf_counter and has no send time of its own, so
# these calls take no time (start = end), and every clock the two read is the stand-in's.

BEDROCK_MODEL = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
_FUNCTIONS = [{"type": "function", "function": {"name": n, "description": f"{n} tool. " * 40,
                                                "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}}}}
              for n in ("bash", "read_file", "search", "edit")]


def _bedrock_traffic(seed, n_turns=10):
    """OpenAI-format calls, as a LiteLLM user writes them: a system prompt marked for caching (its date
    changes now and then), a tool list reordered or extended, a history edit, random reads and gaps."""
    rng = random.Random(seed)
    state = {s: {"day": 1, "tools": _FUNCTIONS[:3], "messages": []} for s in ("conv-a", "conv-b")}
    prompt = {s: 12_000 for s in state}
    traffic, t = [], 1_762_900_000.0
    for i in range(n_turns):
        s = rng.choice(list(state))
        st = state[s]
        change = rng.choice(["none", "none", "date", "reorder", "add_tool", "history"])
        if change == "date":
            st["day"] += 1
        elif change == "reorder":
            st["tools"] = st["tools"][1:] + st["tools"][:1]
        elif change == "add_tool" and len(st["tools"]) < len(_FUNCTIONS):
            st["tools"] = _FUNCTIONS[:len(st["tools"]) + 1]
        elif change == "history" and st["messages"]:
            st["messages"][0] = {"role": "user", "content": f"Rewritten question {i}. " * 30}
        if i < 2 or rng.random() < 0.4:  # this turn ends on a tool's result (a Converse toolResult)
            name = ("bash", "read_file", "search")[i % 3]
            if not st["messages"]:
                st["messages"].append({"role": "user", "content": f"Question {i}. " * 30})
            st["messages"].append({"role": "assistant", "content": None, "tool_calls": [
                {"id": f"tooluse_{i}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps({"arg": f"step {i}"})}}]})
            st["messages"].append({"role": "tool", "tool_call_id": f"tooluse_{i}", "content": f"{name} output {i}. " * 20})
        else:
            if st["messages"]:
                st["messages"].append({"role": "assistant", "content": f"Answer {i}. " * 30})
            st["messages"].append({"role": "user", "content": f"Question {i}. " * 30})
        system = {"role": "system", "content": [{"type": "text", "cache_control": {"type": "ephemeral"},
                                                 "text": f"Today is 2026-12-{st['day']:02d}. " + "You are careful. " * 300}]}
        prompt[s] += 400
        read = rng.choice([0, prompt[s] // 2, prompt[s] - 400])
        write = rng.choice([0, prompt[s] - read - 50])
        usage = {"inputTokens": prompt[s] - read - write, "outputTokens": 10, "cacheReadInputTokens": read,
                 "cacheWriteInputTokens": write, "totalTokens": prompt[s] + 10}
        t += rng.choice([2, 8, 30, 400])
        traffic.append({"start": t, "end": t, "session": s, "messages": [system, *[dict(m) for m in st["messages"]]],
                        "tools": list(st["tools"]), "usage": usage, "id": f"req-{i}"})
    return traffic


class _FrozenClock(_Clock):
    """time() and perf_counter() both the stand-in's: a call takes no time."""

    def perf_counter(self) -> float:
        return self.now


def _all_clocks(clock):
    import contextlib

    from prefixwise import bedrock as bedrock_mod
    from prefixwise import ledger as ledger_mod
    from prefixwise import proxy as proxy_mod
    from prefixwise import sdk as sdk_mod

    @contextlib.contextmanager
    def swapped():
        mods = (proxy_mod, ledger_mod, sdk_mod, bedrock_mod)
        saved = [m.time for m in mods]
        for m in mods:
            m.time = clock
        try:
            yield
        finally:
            for m, s in zip(mods, saved):
                m.time = s
    return swapped()


def _registered(litellm, callback):
    """`callback` registered with LiteLLM for the duration, then removed from every list LiteLLM copied it
    into, so no later test (tests/test_litellm_callback.py) has it called too. LiteLLM ignores a callback
    of a class it already holds, so one left behind would also silently replace the next test's."""
    import contextlib

    @contextlib.contextmanager
    def scope():
        saved = litellm.callbacks
        litellm.callbacks = [*(saved or []), callback]
        try:
            yield callback
        finally:
            litellm.callbacks = saved
            for name in dir(litellm):
                held = getattr(litellm, name, None)
                if isinstance(held, list):
                    while any(c is callback for c in held):
                        held.remove(callback)
    return scope()


def _timed(base):
    class Timed(base):
        """LiteLLM stamps the wall clock: each call is handed on with the traffic's own time (`at`)."""
        at = None

        def log_success_event(self, kwargs, response_obj, start_time, end_time):
            if self.at is not None:
                start_time = end_time = _dt.datetime.fromtimestamp(self.at, _dt.timezone.utc)
            super().log_success_event(kwargs, response_obj, start_time, end_time)
    return Timed


def via_litellm_bedrock(traffic, path):
    """Real LiteLLM, against a stand-in for Bedrock's Converse API. Sets each call's "converse": the body
    LiteLLM sent."""
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    litellm = pytest.importorskip("litellm")
    from prefixwise.litellm_callback import PrefixwiseCallback

    pending = []

    class Bedrock(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            e = pending.pop(0)
            e["converse"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            data = json.dumps({"output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                               "stopReason": "end_turn", "usage": e["usage"], "metrics": {"latencyMs": 1}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("x-amzn-RequestId", e["id"])
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Bedrock)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    clock = _FrozenClock()
    cb = _timed(PrefixwiseCallback)(recorder=Recorder(path, agent_id="litellm"))
    try:
        with _registered(litellm, cb), _all_clocks(clock):
            for n, e in enumerate(traffic, 1):
                clock.now = cb.at = e["start"]
                pending.append(e)
                litellm.completion(model=f"bedrock/{BEDROCK_MODEL}", messages=e["messages"], tools=e["tools"],
                                   api_base=f"http://127.0.0.1:{srv.server_address[1]}", aws_region_name="us-east-1",
                                   aws_access_key_id="AKIDEXAMPLE", aws_secret_access_key="example",
                                   metadata={"session_id": e["session"], "agent_id": AGENT})
                deadline = time.monotonic() + 10
                while cb.recorder.ledger.summary()["requests"] < n:  # LiteLLM logs off the calling thread
                    assert time.monotonic() < deadline, f"LiteLLM call {n} was never recorded"
                    time.sleep(0.01)
            cb.recorder.close()
    finally:
        srv.shutdown()


def via_wrap_bedrock(traffic, path):
    """prefixwise.wrap on a boto3 client, sent the Converse body LiteLLM sent; botocore's Stubber answers
    (checked against the service's published model)."""
    boto3 = pytest.importorskip("boto3")
    from botocore.stub import Stubber

    import prefixwise

    clock = _FrozenClock()
    client = boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="AKIDEXAMPLE",
                          aws_secret_access_key="example")
    with _all_clocks(clock), Stubber(client) as stub:
        rec = Recorder(path, agent_id=AGENT)
        prefixwise.wrap(client, recorder=rec)
        for e in traffic:
            stub.add_response("converse", {
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}}, "stopReason": "end_turn",
                "usage": e["usage"], "metrics": {"latencyMs": 1}, "ResponseMetadata": {"RequestId": e["id"]}})
            clock.now = e["start"]
            with prefixwise.session(e["session"]):
                client.converse(modelId=BEDROCK_MODEL, **e["converse"])
        rec.close()


BEDROCK_ALLOWED: dict = {
    # On LiteLLM's completion route the callback judged a body rebuilt from the caller's messages, whose
    # blocks differ a little in size from the Converse body sent: one size estimate in the evidence differs
    # ("about 11,717 tokens" against "about 11,713"; each number within `_near`), never a verdict or a
    # count. Fixed in #299: delete this entry once that is merged (the test then says so).
    "evidence": ("LiteLLM's completion route judged the caller's messages, not the body sent",
                 lambda a, b: _near_numbers(a, b)),
    # The same cause (#299), in the compaction columns 0.14.0 added: estimated from the blocks' sizes, they
    # are a few tokens apart (2 to 19 on these traffics; up to about 100 once turns end on a tool's result,
    # whose rebuilt block differs more). Only a small difference between two counts.
    "compaction_shrink_tokens": ("estimated from the rebuilt blocks' sizes (#299)", lambda a, b: _near(a, b)),
    "rebuild_overhang_tokens": ("estimated from the rebuilt blocks' sizes (#299)", lambda a, b: _near(a, b)),
}


def _near(a, b, tokens: int = 128) -> bool:
    """Two token counts a few tokens apart (never one missing, never a sign apart beyond that)."""
    return isinstance(a, int) and isinstance(b, int) and abs(a - b) <= tokens


def _near_numbers(a, b) -> bool:
    """The same sentence, each number in it a few tokens from the other's (`_near`, number by number)."""
    split = re.compile(r"(\d[\d,]*)")
    pa, pb = split.split(a or ""), split.split(b or "")
    if len(pa) != len(pb):
        return False
    return all(x == y if i % 2 == 0 else _near(int(x.replace(",", "")), int(y.replace(",", "")))
               for i, (x, y) in enumerate(zip(pa, pb)))


def test_on_bedrock_wrap_gives_litellms_rows(tmp_path):
    """Several traffics in one test, so an allowed difference is checked across all of them."""
    seen, problems = set(), []
    for seed in range(6):
        traffic = _bedrock_traffic(seed)
        via_litellm_bedrock(traffic, str(tmp_path / f"litellm{seed}.db"))
        via_wrap_bedrock(traffic, str(tmp_path / f"wrap{seed}.db"))
        litellm_rows, wrap = _rows(str(tmp_path / f"litellm{seed}.db")), _rows(str(tmp_path / f"wrap{seed}.db"))
        assert len(litellm_rows) == len(traffic) and _waits_on_tools(litellm_rows)
        diffs, found = _compare(litellm_rows, wrap, BEDROCK_ALLOWED)
        seen |= found
        problems += [f"seed {seed}: {d}" for d in diffs]
    problems += _stale(BEDROCK_ALLOWED, seen)
    assert not problems, "wrap (bedrock):\n" + "\n".join(problems[:20])


# -- Gemini (generateContent) -----------------------------------------------------------------------
# Through the proxy (its upstream a real Google host name, whose requests a stand-in answers, as in
# tests/test_gemini_proxy.py) and through prefixwise.wrap's recorder. `import gateway` reads Anthropic's and
# OpenAI's shapes only, so it is not a way in for Gemini. The LiteLLM callback reads Gemini's usage from
# LiteLLM's own raw response, which cannot be made here without copying LiteLLM's internals; its Gemini
# path is covered by tests/test_litellm_callback.py against real LiteLLM.

GEMINI_MODEL = "gemini-4-neon"
_DECLS = [{"name": n, "description": f"{n} tool. " * 40,
           "parameters": {"type": "OBJECT", "properties": {"arg": {"type": "STRING"}}}} for n in ("bash", "read", "search")]


def _gemini_traffic(seed, n_turns=10):
    rng = random.Random(seed)
    state = {s: {"day": 1, "decls": _DECLS[:2], "contents": []} for s in ("conv-a", "conv-b")}
    prompt = {s: 12_000 for s in state}
    traffic, t = [], 1_762_900_000.0
    for i in range(n_turns):
        s = rng.choice(list(state))
        st = state[s]
        change = rng.choice(["none", "none", "date", "reorder", "add_tool", "history"])
        if change == "date":
            st["day"] += 1
        elif change == "reorder":
            st["decls"] = st["decls"][1:] + st["decls"][:1]
        elif change == "add_tool" and len(st["decls"]) < len(_DECLS):
            st["decls"] = _DECLS[:len(st["decls"]) + 1]
        elif change == "history" and st["contents"]:
            st["contents"][0] = {"role": "user", "parts": [{"text": f"Rewritten question {i}. " * 30}]}
        if i < 2 or rng.random() < 0.4:  # this turn ends on a tool's result (a functionResponse)
            name = ("bash", "read", "search")[i % 3]
            if not st["contents"]:
                st["contents"].append({"role": "user", "parts": [{"text": f"Question {i}. " * 30}]})
            st["contents"].append({"role": "model", "parts": [{"functionCall": {"name": name, "args": {"arg": f"step {i}"}}}]})
            st["contents"].append({"role": "user", "parts": [{"functionResponse": {
                "name": name, "response": {"output": f"{name} output {i}. " * 20}}}]})
        else:
            if st["contents"]:
                st["contents"].append({"role": "model", "parts": [{"text": f"Answer {i}. " * 30}]})
            st["contents"].append({"role": "user", "parts": [{"text": f"Question {i}. " * 30}]})
        body = {"systemInstruction": {"parts": [{"text": f"Today is 2026-12-{st['day']:02d}. " + "You are careful. " * 300}]},
                "tools": [{"functionDeclarations": list(st["decls"])}],
                "contents": [dict(c) for c in st["contents"]], "generationConfig": {"temperature": 0.2}}
        prompt[s] += 400
        cached = rng.choice([0, prompt[s] // 2, prompt[s] - 400])
        meta = {"promptTokenCount": prompt[s], "candidatesTokenCount": 10, "totalTokenCount": prompt[s] + 10,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": prompt[s]}]}
        if cached:
            meta["cachedContentTokenCount"] = cached
            meta["cacheTokensDetails"] = [{"modality": "TEXT", "tokenCount": cached}]
        response = {"candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP",
                                    "index": 0}], "usageMetadata": meta, "modelVersion": GEMINI_MODEL,
                    "responseId": f"resp-{i}"}
        t += rng.choice([2, 8, 30, 400])
        traffic.append({"start": t, "end": t + 1.5, "session": s, "body": body, "response": response})
    return traffic


def via_proxy_gemini(traffic, path):
    import threading
    import urllib.parse
    import urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from prefixwise import nofollow
    from prefixwise.engines import gemini_host
    from prefixwise.proxy import PrefixwiseHTTPServer, make_handler

    clock, pending = _Clock(), []

    class Google(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            e = pending.pop(0)
            clock.now = e["end"]
            data = json.dumps(e["response"]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    google = ThreadingHTTPServer(("127.0.0.1", 0), Google)
    threading.Thread(target=google.serve_forever, daemon=True).start()
    real = nofollow.urlopen

    def routed(req, *a, **kw):  # the proxy calls Google's real host name; the stand-in answers
        if isinstance(req, urllib.request.Request) and gemini_host(req.full_url):
            parts = urllib.parse.urlsplit(req.full_url)
            req.full_url = f"http://127.0.0.1:{google.server_address[1]}{parts.path}" + (f"?{parts.query}" if parts.query else "")
        return real(req, *a, **kw)
    nofollow.urlopen = routed
    try:
        with _replay_clock(clock):
            p = PrefixwiseProxy(ledger_path=path, mock=False, upstream_url="https://generativelanguage.googleapis.com",
                                engine="", kv_events="", fixes=(), otel="", collector_url="")
            srv = PrefixwiseHTTPServer(("127.0.0.1", 0), make_handler(p))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                for n, e in enumerate(traffic, 1):
                    clock.now = e["start"]
                    pending.append(e)
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{srv.server_address[1]}/v1beta/models/{GEMINI_MODEL}:generateContent",
                        method="POST", data=json.dumps(e["body"]).encode(),
                        headers={"Content-Type": "application/json", "x-goog-api-key": "dummy-gemini-key",
                                 "x-prefixwise-session-id": e["session"], "x-prefixwise-agent-id": AGENT})
                    with urllib.request.urlopen(req, timeout=10) as r:
                        r.read()
                    _wait_for_rows(p, n)
            finally:
                srv.shutdown()
                p.close()
    finally:
        nofollow.urlopen = real
        google.shutdown()


def via_recorder_gemini(traffic, path):
    clock = _Clock()
    with _replay_clock(clock):
        rec = Recorder(path, agent_id=AGENT)
        for e in traffic:
            clock.now = e["end"]
            rec.record("gemini", {**e["body"], "model": GEMINI_MODEL}, e["response"], api="generate_content",
                       session_id=e["session"], ended_at=e["end"], latency_ms=(e["end"] - e["start"]) * 1000)
        rec.close()


GEMINI_ALLOWED: dict = {
    # prefixwise.wrap prepares a call once it has ended, so the age of another session's shared prefix
    # ("N s earlier another session ...", volatile_prefix_at_start) is measured from the call's end, not its
    # send: off by the call's duration, in that sentence only. #300, once #178 adds prepare(at=): the
    # recorder then passes the send time, and this entry is deleted (the test then says so). Any way in judged through the recorder (LiteLLM too)
    # has it; this traffic, two sessions sharing a system prompt, is the one here that shows it.
    "evidence": ("wrap measures a shared prefix's age from the call's end, not its send",
                 lambda a, b: re.sub(r"\d+ s earlier", "N s earlier", a or "") == re.sub(r"\d+ s earlier", "N s earlier", b or "")),
}


def test_on_gemini_the_recorder_gives_the_proxys_rows(tmp_path):
    """Several traffics in one test, so an allowed difference is checked across all of them."""
    seen, problems = set(), []
    for seed in range(8):
        traffic = _gemini_traffic(seed)
        via_proxy_gemini(traffic, str(tmp_path / f"proxy{seed}.db"))
        via_recorder_gemini(traffic, str(tmp_path / f"sdk{seed}.db"))
        proxy_rows, sdk = _rows(str(tmp_path / f"proxy{seed}.db")), _rows(str(tmp_path / f"sdk{seed}.db"))
        assert len(proxy_rows) == len(traffic) and _waits_on_tools(proxy_rows)
        diffs, found = _compare(proxy_rows, sdk, GEMINI_ALLOWED)
        seen |= found
        problems += [f"seed {seed}: {d}" for d in diffs]
    problems += _stale(GEMINI_ALLOWED, seen)
    assert not problems, "recorder (gemini):\n" + "\n".join(problems[:20])
