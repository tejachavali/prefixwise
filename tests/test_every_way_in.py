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
"""

import datetime as _dt
import json
import random

import pytest

from prefixwise.gateway_import import read_log, replay
from prefixwise.ledger import Ledger
from prefixwise.proxy import PrefixwiseProxy
from prefixwise.sdk import Recorder
from test_gateway_import import _Clock, _replay_clock, _traffic

AGENT = "agent-x"
# Not compared: the row and request ids (random), and what each way in measures of its own work.
NOT_COMPARED = {"id", "request_id", "latency_ms", "overhead_ms"}
# Columns a way in is allowed to differ in, with the reason. Empty is the goal.
ALLOWED: dict[str, dict[str, str]] = {}


def _rows(path: str) -> list[dict]:
    with Ledger(path).reader() as conn:
        conn.row_factory = None
        cur = conn.execute("SELECT * FROM entries ORDER BY recorded_at, id")
        names = [d[0] for d in cur.description]
        return [{k: v for k, v in zip(names, r) if k not in NOT_COMPARED} for r in cur.fetchall()]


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


def via_import(traffic, path, tmp_path, engine=None):
    log = tmp_path / (path.rsplit("/", 1)[-1] + ".jsonl")
    log.write_text("".join(json.dumps({"start_time": e["start"], "end_time": e["end"], "request": e["body"],
                                       "response": e["response"], "request_headers": _headers(e)}) + "\n"
                           for e in traffic))
    entries, bad = read_log(log)
    assert bad == 0
    replay(entries, path, engine=engine)


def via_sdk(traffic, path):
    """prefixwise.wrap records a call after it returns: at its end, with its latency."""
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


def via_litellm(traffic, path):
    """The LiteLLM callback, called as LiteLLM calls it: the body LiteLLM sent (complete_input_dict),
    LiteLLM's response object, and the call's start and end."""
    pytest.importorskip("litellm")
    from prefixwise.litellm_callback import PrefixwiseCallback

    clock = _Clock()
    with _replay_clock(clock):
        cb = PrefixwiseCallback(recorder=Recorder(path, agent_id="litellm"))
        for i, e in enumerate(traffic):
            body = e["body"]
            kwargs = {"model": f"{e['provider']}/{body['model']}", "messages": body.get("messages") or [],
                      "litellm_call_id": f"call-{i}", "call_type": "completion", "stream": False,
                      "litellm_params": {"custom_llm_provider": e["provider"],
                                         "metadata": {"session_id": _session(e), "agent_id": AGENT}},
                      "additional_args": {"complete_input_dict": body}}
            clock.now = e["start"]
            cb.log_pre_api_call(kwargs["model"], kwargs["messages"], kwargs)
            clock.now = e["end"]
            start, end = (_dt.datetime.fromtimestamp(t, _dt.timezone.utc) for t in (e["start"], e["end"]))
            cb.log_success_event(kwargs, _litellm_response(e), start, end)
        cb.recorder.close()


# -- the comparison ---------------------------------------------------------------------------------

def _differences(reference: list[dict], other: list[dict], allowed: dict) -> list[str]:
    """What differs outside the allowed columns; and an allowed column that no longer differs anywhere
    is reported too, so its entry is deleted once the difference is fixed."""
    if len(reference) != len(other):
        return [f"{len(other)} rows, not {len(reference)}"]
    out, seen = [], set()
    for n, (a, b) in enumerate(zip(reference, other)):
        for k in a:
            if a[k] != b.get(k):
                if k in allowed:
                    seen.add(k)
                else:
                    out.append(f"row {n} {k}: {a[k]!r} != {b.get(k)!r}")
    out += [f"{k} is allowed to differ but no longer does: delete its entry" for k in allowed if k not in seen]
    return out


HOSTED = {"import": lambda t, p, tmp: via_import(t, p, tmp), "sdk": lambda t, p, tmp: via_sdk(t, p),
          "litellm": lambda t, p, tmp: via_litellm(t, p)}


@pytest.mark.parametrize("way", HOSTED)
@pytest.mark.parametrize("seed", range(12))
def test_every_way_in_gives_the_proxys_rows(way, seed, tmp_path):
    traffic = _traffic(seed, n_turns=10)
    via_proxy(traffic, str(tmp_path / "proxy.db"))
    HOSTED[way](traffic, str(tmp_path / f"{way}.db"), tmp_path)
    diffs = _differences(_rows(str(tmp_path / "proxy.db")), _rows(str(tmp_path / f"{way}.db")), ALLOWED.get(way, {}))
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


def via_sdk_streamed(traffic, path):
    """prefixwise.wrap on a stream: the call's assembled response, recorded at its end."""
    clock = _Clock()
    with _replay_clock(clock):
        rec = Recorder(path, agent_id=AGENT)
        for e in traffic:
            clock.now = e["end"]
            rec.record(e["provider"], e["body"], e["response"], session_id=_session(e), stream=True,
                       ended_at=e["end"], latency_ms=(e["end"] - e["start"]) * 1000)
        rec.close()


STREAMED = {"import": lambda t, p, tmp: via_import(t, p, tmp), "sdk": lambda t, p, tmp: via_sdk_streamed(t, p),
            "litellm": lambda t, p, tmp: via_litellm(t, p)}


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
    # streamed; verdicts and counts are the proxy's. Fixed on its own (branch import-keeps-stream-flag):
    # delete this entry once that is merged.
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
