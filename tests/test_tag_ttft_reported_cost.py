"""Three facts a request row carries from schema 11 on:

- `tag`: the client's own label (X-Prefixwise-Tag), to group requests by experiment or feature;
- `ttft_ms`: a streamed request's time from the send to the first event of the answer, which reading the
  prompt from the cache shortens; the report sets cache hits beside misses;
- `reported_cost`: what the gateway said the call cost (usage.cost, or x-litellm-response-cost), kept beside
  Prefixwise's own price and compared with it, never used in its place.
"""

import json
import sqlite3
import time
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from test_fail_open import raw_post
from test_proxy import BODY, OPENAI_OK, post, run_proxy, start

from prefixwise import metrics
from prefixwise.ledger import Ledger, LedgerEntry
from prefixwise.pricing import reported_cost
from prefixwise.records import RecordError, TurnRecord


class Upstream:
    """Answers each POST with `payload` (and `headers`), or streams `lines` after `delay` seconds."""

    def __init__(self, payload=None, headers=None, lines=None, delay=0.0):
        self.payload, self.headers, self.lines, self.delay = payload, headers or {}, lines, delay
        self.requests = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"body": body, "headers": {k.lower(): v for k, v in self.headers.items()}})
                if outer.lines is not None:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    for k, v in outer.headers.items():
                        self.send_header(k, v)
                    self.end_headers()
                    time.sleep(outer.delay)  # the prompt being processed: nothing is sent yet
                    for line in outer.lines:
                        self.wfile.write(line)
                        self.wfile.flush()
                    return
                data = json.dumps(outer.payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in outer.headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{start(self.server)}"


def _rows(proxy, columns, n=1, wait=5.0):
    """The ledger's rows, once there are n (a stream's row is written after the client has the answer)."""
    deadline = time.time() + wait
    while True:
        with proxy.ledger.reader() as conn:
            got = conn.execute(f"SELECT {columns} FROM entries ORDER BY id").fetchall()
        if len(got) >= n or time.time() > deadline:
            return got
        time.sleep(0.02)


STREAM = [b'data: {"id":"c1","model":"gpt-5.6","choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n',
          b'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\n',
          b'data: {"id":"c1","choices":[],"usage":{"prompt_tokens":2000,"completion_tokens":1,'
          b'"prompt_tokens_details":{"cached_tokens":1800},"cost":0.00123}}\n\n',
          b"data: [DONE]\n\n"]


# -- the gateway's cost -----------------------------------------------------------------------------

def test_reported_cost_reads_usage_cost_then_the_litellm_header():
    assert reported_cost({"cost": 1.73e-05}) == pytest.approx(1.73e-05)
    assert reported_cost({"cost": "0.5"}) == 0.5
    assert reported_cost({}, {"X-LiteLLM-Response-Cost": " 0.0042 "}) == pytest.approx(0.0042)
    assert reported_cost({"cost": 0.01}, {"x-litellm-response-cost": "9"}) == 0.01  # the body first
    assert reported_cost({"cost": 0}) == 0.0  # a free call is a cost, not none


@pytest.mark.parametrize("value", [True, False, -1, float("nan"), float("inf"), "abc", "", None, [1], {"usd": 1},
                                   2_000_000])
def test_what_is_not_a_cost_in_dollars_is_none(value):
    assert reported_cost({"cost": value}) is None
    assert reported_cost(None, {"x-litellm-response-cost": value}) is None


def test_the_proxy_keeps_the_gateways_cost_and_relays_its_header():
    up = Upstream(payload={**OPENAI_OK, "usage": {**OPENAI_OK["usage"], "cost": 0.0173}})
    proxy, server, port = run_proxy(upstream_url=up.url)
    try:
        status, body, _ = post(port, "/v1/chat/completions", BODY)
        assert status == 200 and body["usage"]["cost"] == 0.0173  # the client's response is unchanged
        up.payload = OPENAI_OK
        up.headers = {"x-litellm-response-cost": "0.0021"}
        _, _, headers = post(port, "/v1/chat/completions", BODY)
        assert headers["x-litellm-response-cost"] == "0.0021"  # relayed to the client
        up.headers = {}
        post(port, "/v1/chat/completions", BODY)
        assert [r[0] for r in _rows(proxy, "reported_cost", n=3)] == [0.0173, 0.0021, None]
    finally:
        server.shutdown()
        up.server.shutdown()


def test_a_failed_request_has_no_reported_cost():
    up = Upstream(payload={"error": {"type": "overloaded"}, "usage": {"cost": 5}})
    proxy, server, port = run_proxy(upstream_url=up.url)
    try:
        proxy._forward = lambda *a, **k: (529, {"error": {"type": "overloaded"}, "usage": {"cost": 5}})
        post(port, "/v1/chat/completions", BODY)
        assert _rows(proxy, "status, reported_cost") == [(529, None)]
    finally:
        server.shutdown()
        up.server.shutdown()


def test_metrics_compare_the_gateways_cost_with_prefixwises_on_the_same_rows(tmp_path):
    led = Ledger(str(tmp_path / "l.db"))
    base = dict(session_id="s", agent_id="a", provider="openai", model="m", cause="none", prompt_tokens=10,
                cached_tokens=5, avoidable_tokens=0, avoidable_cost=None)
    led.record(LedgerEntry(**base, cost=0.010, reported_cost=0.012))
    led.record(LedgerEntry(**base, cost=0.020, reported_cost=0.020))
    led.record(LedgerEntry(**base, cost=None, reported_cost=0.5))  # unpriced here: not compared
    led.record(LedgerEntry(**base, cost=0.7))  # no gateway figure: not compared
    led.record(LedgerEntry(**{**base, "cause": None}, status=500, error="x", cost=None, reported_cost=9.0))
    m = metrics.summary(led)
    assert m["requests_cost_reported"] == 3 and m["reported_cost_usd"] == pytest.approx(0.532)
    assert m["requests_cost_compared"] == 2
    assert m["compared_reported_cost_usd"] == pytest.approx(0.032)
    assert m["compared_cost_usd"] == pytest.approx(0.030)


# -- the tag ----------------------------------------------------------------------------------------

def test_the_tag_is_recorded_and_never_forwarded():
    up = Upstream(payload=OPENAI_OK)
    proxy, server, port = run_proxy(upstream_url=up.url)
    try:
        post(port, "/v1/chat/completions", BODY, {"X-Prefixwise-Tag": "  prompt-v2  "})
        post(port, "/v1/chat/completions", BODY)
        post(port, "/v1/chat/completions", BODY, {"X-Prefixwise-Tag": "naïve"})  # not printable ASCII: no tag
        assert [r[0] for r in _rows(proxy, "tag", n=3)] == ["prompt-v2", None, None]
        assert all(not any(k.startswith("x-prefixwise") for k in r["headers"]) for r in up.requests)
        assert all("tag" not in r["body"] for r in up.requests)
    finally:
        server.shutdown()
        up.server.shutdown()


def test_a_tag_longer_than_64_characters_is_refused_before_anything_is_sent():
    up = Upstream(payload=OPENAI_OK)
    proxy, server, port = run_proxy(upstream_url=up.url)
    try:
        status, body, _ = post(port, "/v1/chat/completions", BODY, {"X-Prefixwise-Tag": "x" * 65})
        assert status == 400 and "x-prefixwise-tag" in body["error"]["message"]
        assert up.requests == []
        status, _, _ = post(port, "/v1/chat/completions", BODY, {"X-Prefixwise-Tag": "x" * 64})
        assert status == 200
    finally:
        server.shutdown()
        up.server.shutdown()


def test_tag_is_a_dimension_a_filter_and_a_report_grouping(tmp_path, capsys):
    led = Ledger(str(tmp_path / "l.db"))
    base = dict(session_id="s", agent_id="a", provider="openai", model="m", prompt_tokens=100,
                avoidable_cost=None)
    led.record(LedgerEntry(**base, cause="none", cached_tokens=90, avoidable_tokens=0, tag="a"))
    led.record(LedgerEntry(**base, cause="volatile_system", cached_tokens=0, avoidable_tokens=100, legit=False,
                           tag="b"))
    led.record(LedgerEntry(**base, cause="none", cached_tokens=90, avoidable_tokens=0))
    by = {r["tag"]: r for r in metrics.query(led, ["requests", "avoidable_tokens"], by="tag")}
    assert by["a"]["requests"] == 1 and by["b"]["avoidable_tokens"] == 100 and by[None]["requests"] == 1
    assert metrics.query(led, ["requests"], filters={"tag": "b"})[0]["requests"] == 1
    assert [r["tag"] for r in led.rollup("tag")][0] == "b"  # most avoidable first

    from prefixwise.cli import main
    assert main(["report", "--ledger", str(tmp_path / "l.db"), "--by", "tag"]) == 0
    out = capsys.readouterr().out
    rows = [line.split() for line in out.splitlines() if line.strip().startswith(("a ", "b "))]
    assert {r[0] for r in rows} == {"a", "b"}
    assert main(["export", "--ledger", str(tmp_path / "l.db"), "--where", "tag=b"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert [r["tag"] for r in lines] == ["b"]


# -- time to the first event ------------------------------------------------------------------------

def test_a_stream_records_the_time_to_its_first_event():
    up = Upstream(lines=STREAM, delay=0.25, headers={"x-litellm-response-cost": "0.5"})
    proxy, server, port = run_proxy(upstream_url=up.url)
    try:
        raw = raw_post(port, "/v1/chat/completions", json.dumps({**BODY, "stream": True}).encode())
        assert b"[DONE]" in raw  # the stream reaches the client unchanged
        ((ttft, latency, stream, cost),) = _rows(proxy, "ttft_ms, latency_ms, stream, reported_cost")
        assert stream == 1 and 240 <= ttft <= latency
        assert cost == pytest.approx(0.00123)  # the stream's usage.cost, before the header's figure
    finally:
        server.shutdown()
        up.server.shutdown()


def test_a_request_not_streamed_has_no_time_to_first_event():
    up = Upstream(payload=OPENAI_OK)
    proxy, server, port = run_proxy(upstream_url=up.url)
    try:
        post(port, "/v1/chat/completions", BODY)
        assert _rows(proxy, "ttft_ms") == [(None,)]
    finally:
        server.shutdown()
        up.server.shutdown()


def test_the_report_sets_hits_beside_misses_and_the_gateways_cost_beside_its_own(tmp_path, capsys):
    led = Ledger(str(tmp_path / "l.db"))
    base = dict(session_id="s", agent_id="a", provider="openai", model="m", prompt_tokens=100,
                avoidable_tokens=0, avoidable_cost=None, stream=True)
    for ms in (100, 120, 140):
        led.record(LedgerEntry(**base, cause="none", cached_tokens=90, ttft_ms=ms, cost=0.01, reported_cost=0.011))
    for ms in (600, 900):
        led.record(LedgerEntry(**base, cause="ttl_expired", cached_tokens=0, ttft_ms=ms, cost=0.02))
    led.record(LedgerEntry(**{**base, "stream": False}, cause="ttl_expired", cached_tokens=0))  # not streamed
    groups = {r["cache"]: r for r in metrics.query(led, ["requests", "requests_ttft", "ttft_ms_p50"], by="cache")}
    assert groups["hit"]["ttft_ms_p50"] == 120 and groups["miss"]["ttft_ms_p50"] == 750
    assert groups["miss"]["requests"] == 3 and groups["miss"]["requests_ttft"] == 2
    assert metrics.query(led, ["requests"], filters={"cache": "hit"})[0]["requests"] == 3

    from prefixwise.cli import main
    assert main(["report", "--ledger", str(tmp_path / "l.db"), "--detail"]) == 0
    out = capsys.readouterr().out
    first = next(line for line in out.splitlines() if line.startswith("First event (streams)"))
    assert "cache hits 120 ms median" in first and "misses 750 ms median" in first
    assert "(3 requests)" in first and "(2 requests)" in first
    gateway = next(line for line in out.splitlines() if line.startswith("Gateway-reported cost"))
    assert "on 3 requests" in gateway and "gateway $0.0330" in gateway and "Prefixwise $0.0300" in gateway
    assert "-9.1%" in gateway

    assert main(["report", "--ledger", str(tmp_path / "l.db"), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["first_event"]["hit"] == {"requests": 3, "p50_ms": 120, "p95_ms": pytest.approx(138)}
    assert data["reported_cost"]["compared_requests"] == 3


def test_the_report_adds_nothing_without_the_data(tmp_path, capsys):
    led = Ledger(str(tmp_path / "l.db"))
    led.record(LedgerEntry(session_id="s", agent_id="a", provider="openai", model="m", cause="none",
                           prompt_tokens=100, cached_tokens=90, avoidable_tokens=0, avoidable_cost=None))
    from prefixwise.cli import main
    assert main(["report", "--ledger", str(tmp_path / "l.db"), "--detail"]) == 0
    out = capsys.readouterr().out
    assert "First event" not in out and "Gateway-reported" not in out


# -- records, ledger, integrations ---------------------------------------------------------------

def _record(**kw):
    return TurnRecord(provider="openai", api="chat", model="m", session_id="s", agent_id="a", request_id="r", **kw)


def test_the_fields_travel_in_a_record_and_are_left_out_while_empty():
    plain = _record().to_dict()
    assert not {"tag", "ttft_ms", "reported_cost"} & set(plain)  # an older collector still reads it
    full = _record(tag="exp", ttft_ms=412.5, reported_cost=0.01)
    back = TurnRecord.from_dict(full.to_dict())
    assert (back.tag, back.ttft_ms, back.reported_cost) == ("exp", 412.5, 0.01)


@pytest.mark.parametrize("field,value", [("tag", 5), ("ttft_ms", -1), ("ttft_ms", "9"), ("reported_cost", True),
                                         ("reported_cost", float("nan"))])
def test_a_record_with_a_malformed_field_is_refused(field, value):
    d = _record().to_dict()
    d[field] = value
    with pytest.raises(RecordError):
        TurnRecord.from_dict(d)


def test_a_schema_10_ledger_gains_the_columns_in_place(tmp_path):
    path = str(tmp_path / "old.db")
    led = Ledger(path)
    led.record(LedgerEntry(session_id="s", agent_id="a", provider="openai", model="m", cause="none",
                           prompt_tokens=1, cached_tokens=1, avoidable_tokens=0, avoidable_cost=None))
    led.conn.close()
    conn = sqlite3.connect(path)  # back to schema 10: the three columns removed
    for col in ("tag", "ttft_ms", "reported_cost"):
        conn.execute(f"ALTER TABLE entries DROP COLUMN {col}")
    conn.commit()
    conn.close()
    led = Ledger(path)
    with led.reader() as c:
        cols = {r[1] for r in c.execute("PRAGMA table_info(entries)")}
        assert {"tag", "ttft_ms", "reported_cost"} <= cols
        assert c.execute("SELECT tag, ttft_ms, reported_cost FROM entries").fetchall() == [(None, None, None)]


def test_the_sdk_records_a_tag_a_first_event_time_and_a_cost(tmp_path):
    from prefixwise.sdk import Recorder
    rec = Recorder(str(tmp_path / "sdk.db"))
    entry = rec.record("openai", {**BODY, "stream": True}, OPENAI_OK, tag="exp", ttft_ms=210.0, latency_ms=900.0,
                       reported_cost=0.004)
    assert (entry.tag, entry.ttft_ms, entry.reported_cost) == ("exp", 210.0, 0.004)
    plain = rec.record("openai", BODY, OPENAI_OK, ttft_ms=210.0, latency_ms=900.0)  # not streamed: no ttft
    assert plain.ttft_ms is None and plain.tag is None and plain.reported_cost is None
    late = rec.record("openai", {**BODY, "stream": True}, OPENAI_OK, ttft_ms=1000.0, latency_ms=900.0)
    assert late.ttft_ms is None  # after the end: not a first-event time


def test_the_litellm_callback_passes_litellms_cost_and_first_chunk(monkeypatch):
    from prefixwise.litellm_callback import PrefixwiseCallback
    cb = PrefixwiseCallback()
    seen = {}
    monkeypatch.setattr(cb.recorder, "record", lambda *a, **k: seen.update(k))
    start = datetime(2026, 12, 5, 12, 0, 0)
    kwargs = {"model": "gpt-5.6", "custom_llm_provider": "openai", "stream": True,
              "messages": BODY["messages"], "response_cost": 0.0042,
              "completion_start_time": start + timedelta(milliseconds=350),
              "litellm_params": {"metadata": {"tag": "exp"}},
              "additional_args": {"complete_input_dict": {"model": "gpt-5.6", "messages": BODY["messages"],
                                                          "stream": True}}}
    cb.log_success_event(kwargs, OPENAI_OK, start, start + timedelta(seconds=2))
    assert seen.get("reported_cost") == 0.0042 and seen.get("tag") == "exp"
    assert seen.get("ttft_ms") == pytest.approx(350.0)


def test_a_gateway_log_imports_its_cost_and_first_byte(tmp_path):
    from prefixwise.gateway_import import read_log, replay
    log = tmp_path / "log.jsonl"
    entry = {"request": {**{k: v for k, v in BODY.items() if k not in ("session_id", "agent_id")}, "stream": True},
             "response": OPENAI_OK, "start_time": 1_765_000_000.0, "latency_ms": 2000, "ttft_ms": 300,
             "response_cost": 0.0031, "headers": {"X-Prefixwise-Tag": "imported"}}
    log.write_text(json.dumps(entry) + "\n")
    entries, _ = read_log(str(log))
    replay(entries, str(tmp_path / "l.db"))
    led = Ledger(str(tmp_path / "l.db"))
    with led.reader() as c:
        assert c.execute("SELECT tag, ttft_ms, reported_cost FROM entries").fetchall() == [("imported", 300.0, 0.0031)]
