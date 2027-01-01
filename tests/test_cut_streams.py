"""A stream that is not a whole answer is a failure row on every edge that reads one (#184, item 63).

The proxy has recorded a stream cut before the model finished (`upstream_dropped`) and one ended by an error event
(named by its type) as failures since #186. The vLLM middleware and `prefixwise.wrap` read their streams on their own
and recorded both as answers, with a verdict from partial or no usage. All three now share one rule
(`proxy.stream_failure`).
"""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from prefixwise.proxy import StreamAccumulator
from test_asgi import FakeEngine, call, middleware

BASE = {"id": "c1", "object": "chat.completion.chunk", "model": "m"}
FIRST = b"data: " + json.dumps({**BASE, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "he"}}]}).encode() + b"\n\n"
FINISH = b"data: " + json.dumps({**BASE, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}).encode() + b"\n\n"
USAGE = b"data: " + json.dumps({**BASE, "choices": [], "usage": {"prompt_tokens": 2000, "completion_tokens": 2,
                                                                  "prompt_tokens_details": {"cached_tokens": 0}}}).encode() + b"\n\n"
DONE = b"data: [DONE]\n\n"
ERROR = b'data: {"error": {"type": "overloaded_error", "message": "busy"}}\n\n'
STREAMS = {"whole": [FIRST, FINISH, USAGE, DONE], "cut": [FIRST], "error event": [FIRST, ERROR]}
EXPECTED = {"whole": None, "cut": "upstream_dropped", "error event": "overloaded_error"}
BODY = {"model": "m", "stream": True, "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": "hi"}]}


def _row(ledger):
    ledger.flush()
    [row] = ledger.recent(5)
    return {k: row.get(k) for k in ("status", "error", "cause", "stream")}


@pytest.mark.parametrize("kind", list(STREAMS))
def test_the_rule_reads_an_ended_stream(kind):
    from prefixwise.proxy import stream_failure
    acc = StreamAccumulator("openai")
    for line in b"".join(STREAMS[kind]).splitlines(keepends=True):
        acc.feed(line)
    assert stream_failure(acc) == EXPECTED[kind]


def test_an_unreadable_event_is_not_recorded_and_the_rule_orders_its_reasons():
    from prefixwise.proxy import stream_failure
    acc = StreamAccumulator("openai")
    acc.finished, acc.unreadable = True, True
    assert stream_failure(acc) == "not_recorded"
    acc.error = "overloaded_error"  # an error event names the failure first
    assert stream_failure(acc) == "overloaded_error"


# -- the vLLM middleware -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", list(STREAMS))
def test_the_vllm_middleware_records_a_stream_that_is_not_whole_as_a_failure(kind):
    chunks = b"".join(STREAMS[kind])
    mw = middleware(FakeEngine([("sse", [chunks[:30], chunks[30:]])]))
    status, _, body, _ = call(mw, "POST", "/v1/chat/completions", BODY)
    assert status == 200 and body == chunks  # relayed as it came, whatever is recorded
    row = _row(mw.proxy.ledger)
    if EXPECTED[kind] is None:
        assert (row["error"], row["cause"]) == (None, "first_write")
    else:  # as the proxy records it: the upstream's status, the failure's name, no verdict
        assert row == {"status": 200, "error": EXPECTED[kind], "cause": None, "stream": 1}


def test_after_a_cut_stream_the_conversations_next_turn_is_not_held_back():
    """The cut turn's recording is let go (end_recording): the next turn of its conversation is judged at once."""
    import time
    h = {"x-prefixwise-session-id": "s"}
    mw = middleware(FakeEngine([("sse", [FIRST]), ("sse", [b"".join(STREAMS["whole"])])]))
    call(mw, "POST", "/v1/chat/completions", BODY, h)
    began = time.perf_counter()
    call(mw, "POST", "/v1/chat/completions", BODY, h)
    assert time.perf_counter() - began < 1.0
    mw.proxy.ledger.flush()
    assert [r["error"] for r in reversed(mw.proxy.ledger.recent(5))] == ["upstream_dropped", None]


# -- prefixwise.wrap ---------------------------------------------------------------------------------------------------

class Upstream:
    """An OpenAI-compatible server that streams STREAMS[kind], the kind named by the request path."""

    def __init__(self):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                kind = self.path.split("/")[1].replace("-", " ")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"".join(STREAMS[kind]))
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def url(self, kind):
        return f"http://127.0.0.1:{self.server.server_port}/{kind.replace(' ', '-')}/v1"


@pytest.fixture(scope="module")
def upstream():
    up = Upstream()
    yield up
    up.server.shutdown()


def _consume(client):
    try:
        for _ in client.chat.completions.create(**BODY):
            pass
    except Exception as exc:  # noqa: BLE001 - an error event: the SDK raises it to the caller, as it should
        return type(exc).__name__
    return None


@pytest.mark.parametrize("kind", list(STREAMS))
def test_wrap_records_a_stream_that_is_not_whole_as_a_failure(upstream, kind):
    openai = pytest.importorskip("openai")
    import prefixwise
    from prefixwise.sdk import Recorder
    rec = Recorder(":memory:")
    raised = _consume(prefixwise.wrap(openai.OpenAI(base_url=upstream.url(kind), api_key="sk-test"), recorder=rec))
    assert (raised is not None) == (kind == "error event")  # what the caller sees is the SDK's own behaviour
    row = _row(rec.ledger)
    if EXPECTED[kind] is None:
        assert (row["error"], row["cause"]) == (None, "first_write")
    else:  # wrap's status for a stream the upstream broke is 502 (as before); the failure is named as the proxy names it
        assert (row["status"], row["error"], row["cause"]) == (502, EXPECTED[kind], None)


def test_wraps_async_stream_records_a_cut_one_as_a_failure(upstream):
    openai = pytest.importorskip("openai")
    import prefixwise
    from prefixwise.sdk import Recorder
    rec = Recorder(":memory:")
    client = prefixwise.wrap(openai.AsyncOpenAI(base_url=upstream.url("cut"), api_key="sk-test"), recorder=rec)

    async def run():
        async for _ in await client.chat.completions.create(**BODY):
            pass
    asyncio.run(run())
    assert _row(rec.ledger)["error"] == "upstream_dropped"


def test_wrap_names_an_anthropic_streams_error_event_by_its_type():
    """Anthropic's SDK raises the error event with the whole event as the exception's body."""
    from prefixwise.sdk import _Call, _Tap
    from prefixwise.sdk import Recorder

    class Raised(Exception):
        body = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    rec = Recorder(":memory:")
    tap = _Tap(_Call(rec, "anthropic", "chat", {"model": "claude-sonnet-5-5", "max_tokens": 9, "stream": True,
                                                "messages": [{"role": "user", "content": "hi"}]}, None), False)
    tap.stopped(Raised())
    assert _row(rec.ledger)["error"] == "overloaded_error"
    tap = _Tap(_Call(rec, "anthropic", "chat", {"model": "claude-sonnet-5-5", "max_tokens": 9, "stream": True,
                                                "messages": [{"role": "user", "content": "hi"}]}, None), False)
    tap.stopped(ConnectionError("reset"))  # no body: a broken connection
    rec.ledger.flush()
    assert rec.ledger.recent(1)[0]["error"] == "upstream_dropped"
