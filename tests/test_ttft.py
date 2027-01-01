"""A streamed answer's time to its first bytes (#395): what a cache hit is worth in time, not only in money.

Recorded as `ttft_ms` on a judged, streamed turn by every edge that sees the stream, and set beside whether most of the
prompt came from the cache: `report --detail`, `/api/v1/breakdown?by=cache&metrics=ttft_ms_p50`.
"""

import datetime
import json
import sqlite3
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from prefixwise.ledger import _MIGRATIONS, SCHEMA_VERSION, Ledger, LedgerEntry
from prefixwise.records import RecordError, TurnRecord, ttft_ms_of
from test_proxy import post, run_proxy, start

CONTENT = b'data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'
FINISH = (b'data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
          b'"usage":{"prompt_tokens":2000,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":0}}}\n\n')
DONE = b"data: [DONE]\n\n"
BODY = {"model": "gpt-5.6", "messages": [{"role": "user", "content": "hi"}]}


class Paced:
    """An OpenAI-compatible server: a stream's first line `first` seconds after the headers, the rest `rest` seconds
    later; a JSON answer after `first + rest`."""

    def __init__(self, first: float, rest: float):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if not body.get("stream"):
                    time.sleep(first + rest)
                    data = json.dumps({"id": "c1", "object": "chat.completion", "model": "m", "choices": [
                        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
                        "usage": {"prompt_tokens": 2000, "completion_tokens": 1}}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.flush()
                time.sleep(first)
                self.wfile.write(CONTENT)
                self.wfile.flush()
                time.sleep(rest)
                self.wfile.write(FINISH + DONE)
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{start(self.server)}/v1"


def _rows(ledger, columns="ttft_ms, latency_ms, stream"):
    ledger.flush()
    with ledger.reader() as c:
        return [tuple(r) for r in c.execute(f"SELECT {columns} FROM entries ORDER BY id")]


def _stream(port):
    import urllib.request
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", method="POST",
                                 data=json.dumps({**BODY, "stream": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.read()


def test_serve_records_the_time_to_a_streams_first_bytes_and_none_for_an_answer_sent_whole():
    up = Paced(0.3, 0.5)
    proxy, server, port = run_proxy(upstream_url=up.url)
    try:
        assert DONE in _stream(port)
        assert post(port, "/v1/chat/completions", BODY)[0] == 200
        for _ in range(50):  # (a stream's row is written once the client has its end)
            if len(_rows(proxy.ledger)) == 2:
                break
            time.sleep(0.05)
    finally:
        server.shutdown()
        up.server.shutdown()
    (ttft, latency, stream), whole = _rows(proxy.ledger)
    assert stream == 1 and isinstance(ttft, int)
    assert 280 <= ttft < 700 and latency - ttft >= 450  # the first line came 0.3 s in, the end 0.5 s after it
    assert whole[0] is None and whole[2] == 0


def test_the_vllm_middleware_records_it_for_a_stream():
    from test_asgi import FakeEngine, call, middleware
    events = CONTENT + FINISH + DONE
    eng = FakeEngine([("sse", [events[:40], events[40:]]), ("json", {
        "id": "c2", "object": "chat.completion", "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "x"}}],
        "usage": {"prompt_tokens": 2000, "completion_tokens": 1}})])
    mw = middleware(eng)
    call(mw, "POST", "/v1/chat/completions", {**BODY, "stream": True})
    call(mw, "POST", "/v1/chat/completions", BODY)
    (ttft, latency, _), whole = _rows(mw.proxy.ledger)
    assert ttft is not None and ttft <= latency and whole[0] is None


def test_wrap_records_it_from_the_first_event_of_the_sdks_stream():
    openai = pytest.importorskip("openai")
    import prefixwise
    from prefixwise.sdk import Recorder
    up, rec = Paced(0.3, 0.4), Recorder(":memory:")
    client = prefixwise.wrap(openai.OpenAI(base_url=up.url, api_key="sk-test"), recorder=rec)
    try:
        for _ in client.chat.completions.create(**BODY, stream=True):
            pass
        client.chat.completions.create(**BODY)
    finally:
        up.server.shutdown()
    (ttft, latency, stream), whole = _rows(rec.ledger)
    assert stream == 1 and 280 <= ttft < 680 and latency - ttft >= 350
    assert whole[0] is None


@pytest.mark.parametrize("stream, expected", [(True, 640), (False, None)])
def test_the_litellm_callback_reads_its_completion_start_time_for_a_stream_only(stream, expected):
    from test_litellm_callback import _kwargs, _response

    from prefixwise.litellm_callback import PrefixwiseCallback
    from prefixwise.sdk import Recorder
    start = datetime.datetime(2026, 12, 22, 10, 0, 0)
    # (the row's stream flag is the body LiteLLM sent, as on every LiteLLM row)
    sent = {"model": "claude-haiku-5-5", "max_tokens": 64, "stream": stream, "messages": [{"role": "user", "content": "hi"}]}
    kw = _kwargs(stream=stream, completion_start_time=start + datetime.timedelta(milliseconds=640.7),
                 additional_args={"complete_input_dict": sent})
    rec = Recorder(":memory:")
    PrefixwiseCallback(recorder=rec)._record(kw, _response({"prompt_tokens": 10, "completion_tokens": 1,
                                                                        "cache_read_input_tokens": 0,
                                                                        "cache_creation_input_tokens": 0}), start,
                                             start + datetime.timedelta(seconds=2))
    assert _rows(rec.ledger, "ttft_ms") == [(expected,)]


def test_an_imported_log_line_gives_it_for_a_streamed_call(tmp_path):
    from prefixwise.gateway_import import read_log, replay
    usage = {"prompt_tokens": 2000, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 0}}
    response = {"id": "c1", "object": "chat.completion", "model": "gpt-5.6", "usage": usage,
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "x"}}]}
    log = tmp_path / "g.jsonl"
    log.write_text("\n".join(json.dumps({"start_time": 1_766_000_000 + 60 * i, "latency_ms": 2000, "response": response,
                                         "request": {**BODY, "stream": stream}, **extra})
                             for i, (stream, extra) in enumerate([(True, {"ttft_ms": 450}), (False, {"ttft_ms": 450}),
                                                                  (True, {})])))
    entries, _ = read_log(log)
    replay(entries, str(tmp_path / "l.db"))
    got = sqlite3.connect(tmp_path / "l.db").execute("SELECT ttft_ms FROM entries ORDER BY recorded_at").fetchall()
    assert got == [(450,), (None,), (None,)]


def test_an_imported_ttft_with_no_duration_is_kept(tmp_path):
    from prefixwise.gateway_import import read_log, replay
    usage = {"prompt_tokens": 2000, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 0}}
    response = {"id": "c1", "object": "chat.completion", "model": "gpt-5.6", "usage": usage,
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "x"}}]}
    log = tmp_path / "g.jsonl"
    log.write_text("\n".join(json.dumps({"start_time": 1_766_000_000 + 60 * i, "response": response,
                                         "request": {**BODY, "stream": stream}, **extra})
                             for i, (stream, extra) in enumerate([(True, {"ttft_ms": 125}),
                                                                  (False, {"ttft_ms": 125})])))
    entries, _ = read_log(log)
    replay(entries, str(tmp_path / "l.db"))
    got = sqlite3.connect(tmp_path / "l.db").execute("SELECT ttft_ms FROM entries ORDER BY recorded_at").fetchall()
    assert got == [(125,), (None,)]


@pytest.mark.parametrize("ttft_ms", [1, 100, 123, 125, 412.9])
def test_an_imported_ttft_with_no_duration_keeps_its_exact_value(tmp_path, ttft_ms):
    from prefixwise.gateway_import import entry_of, read_log, replay
    usage = {"prompt_tokens": 2000, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 0}}
    response = {"id": "c1", "object": "chat.completion", "model": "gpt-5.6", "usage": usage,
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "x"}}]}
    raw = {"start_time": 1_766_000_000, "response": response, "request": {**BODY, "stream": True},
           "ttft_ms": ttft_ms}
    entry = entry_of(raw)
    assert entry["ttft_ms"] == ttft_ms and entry["end"] == entry["start"] and entry["timed"] is False
    log = tmp_path / "g.jsonl"
    log.write_text(json.dumps(raw))
    entries, _ = read_log(log)
    replay(entries, str(tmp_path / "l.db"))
    got = sqlite3.connect(tmp_path / "l.db").execute("SELECT ttft_ms FROM entries").fetchall()
    assert got == [(int(ttft_ms),)]


# -- across the wire ----------------------------------------------------------------------------------------------------

def _record(ttft=412.9, fail=False):
    """The record a proxy hands its collector for one streamed turn whose first bytes came `ttft` ms in."""
    from prefixwise.proxy import PrefixwiseProxy
    p = PrefixwiseProxy(mock=True, ledger_path=":memory:")
    seen = []
    name = "ingest_failure" if fail else "ingest"
    real = getattr(p.collector, name)
    setattr(p.collector, name, lambda rec: (seen.append(rec), real(rec))[1])
    ctx = p.prepare("openai", {**BODY, "stream": True}, {})
    ctx["ttft_ms"] = ttft
    if fail:
        p.record_failure(ctx, 502, error="upstream_dropped")
    else:
        p.finalize(ctx, 200, {"id": "c1", "model": "gpt-5.6", "usage": {"prompt_tokens": 2000, "completion_tokens": 1}})
    return seen[0]


def test_it_crosses_the_wire_on_a_judged_turn_and_comes_back_whole():
    rec = _record()
    assert rec.ttft_ms == 412
    wire = json.loads(json.dumps(rec.to_dict()))
    assert "ttft_ms" not in wire and "ttft:412" in wire["blocks"][0]["volatile"]
    back = TurnRecord.from_dict(wire)
    assert back.ttft_ms == 412 and "ttft:412" not in back.blocks[0].volatile


def test_a_failure_carries_none():
    wire = json.loads(json.dumps(_record(fail=True).to_dict()))
    assert not any(v.startswith("ttft:") for b in wire["blocks"] for v in b["volatile"])


@pytest.mark.parametrize("bad", ["ttft:", "ttft:-1", "ttft:1.5", "ttft:1234567890", "ttft:abc"])
def test_a_malformed_one_is_refused(bad):
    wire = json.loads(json.dumps(_record(ttft=None).to_dict()))
    wire["blocks"][0]["volatile"].append(bad)
    with pytest.raises(RecordError):
        TurnRecord.from_dict(wire)


def test_one_on_a_carrier_or_sent_as_a_field_is_refused():
    wire = json.loads(json.dumps(_record(fail=True).to_dict()))
    wire["blocks"][0]["volatile"].append("ttft:5")
    with pytest.raises(RecordError):
        TurnRecord.from_dict(wire)
    with pytest.raises(RecordError):
        TurnRecord.from_dict({**json.loads(json.dumps(_record().to_dict())), "ttft_ms": 5})


def _records_at(rev: str):
    """records.py as released at `rev`, loaded beside today's package; skipped without the repository's history."""
    import importlib.util
    import os
    import subprocess
    import sys
    try:
        source = subprocess.run(["git", "show", f"{rev}:src/prefixwise/records.py"], capture_output=True, text=True,
                                check=True, cwd=os.path.dirname(os.path.abspath(__file__))).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"the source at {rev} is not available (no git history)")
    spec = importlib.util.spec_from_loader(f"prefixwise._records_{rev}", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "prefixwise"
    sys.modules[spec.name] = mod
    try:
        exec(compile(source, f"records_{rev}.py", "exec"), mod.__dict__)
    finally:
        del sys.modules[spec.name]
    return mod


def test_a_0_19_0_collector_accepts_a_judged_turn_that_carries_it():
    wire = json.loads(json.dumps(_record().to_dict()))
    old = _records_at("6131acc").TurnRecord.from_dict(wire)  # 0.19.0: no RecordError, the record is not lost
    assert old.request_id == wire["request_id"]


@pytest.mark.parametrize("ms, kept", [(0, 0), (412.9, 412), (2e9, 999_999_999), (-1, None), (float("nan"), None),
                                      (float("inf"), None), (True, None), ("5", None)])
def test_whole_milliseconds_cut_as_the_rust_edge_cuts_them(ms, kept):
    assert ttft_ms_of(ms) == kept


# -- reading it back ----------------------------------------------------------------------------------------------------

def _ledger(tmp_path):
    led = Ledger(str(tmp_path / "l.db"))
    for cached, ttft in ((1800, 300), (1900, 500), (2000, 400), (0, 1500), (100, 2500), (2000, None), (0, None)):
        led.record(LedgerEntry(session_id="s", agent_id="a", provider="openai", model="gpt-5.6", cause="none",
                               prompt_tokens=2000, cached_tokens=cached, avoidable_tokens=0, avoidable_cost=None,
                               legit=True, stream=ttft is not None, ttft_ms=ttft))
    led.flush()
    return led


def test_report_sets_hits_beside_misses(tmp_path, capsys):
    from prefixwise.cli import main
    _ledger(tmp_path)
    assert main(["report", "--ledger", str(tmp_path / "l.db"), "--detail"]) == 0
    out = capsys.readouterr().out
    assert ("Time to first token median 400 ms when most of the prompt came from the cache (3 streams), "
            "2,000 ms when it did not (2 streams)") in out
    assert main(["report", "--ledger", str(tmp_path / "l.db"), "--json"]) == 0
    got = json.loads(capsys.readouterr().out)["ttft"]
    assert got == {"hit": {"ms": 400, "requests": 3}, "miss": {"ms": 2000, "requests": 2}}


def test_report_says_nothing_of_it_without_a_stream(tmp_path, capsys):
    from prefixwise.cli import main
    led = Ledger(str(tmp_path / "l.db"))
    led.record(LedgerEntry(session_id="s", agent_id="a", provider="openai", model="m", cause="none", prompt_tokens=10,
                           cached_tokens=0, avoidable_tokens=0, avoidable_cost=None, legit=True))
    led.flush()
    assert main(["report", "--ledger", str(tmp_path / "l.db"), "--detail"]) == 0
    assert "Time to first token" not in capsys.readouterr().out


def test_report_with_misses_only_says_what_they_were(tmp_path, capsys):
    from prefixwise.cli import main
    led = Ledger(str(tmp_path / "l.db"))
    led.record(LedgerEntry(session_id="s", agent_id="a", provider="openai", model="m", cause="first_write",
                           prompt_tokens=2000, cached_tokens=0, avoidable_tokens=0, avoidable_cost=None, legit=True,
                           stream=True, ttft_ms=401))
    led.flush()
    assert main(["report", "--ledger", str(tmp_path / "l.db"), "--detail"]) == 0
    assert ("Time to first token median 401 ms when most of the prompt did not come from the cache (1 stream)"
            in capsys.readouterr().out)


def test_the_api_breaks_it_down_by_cache(tmp_path):
    from types import SimpleNamespace

    from prefixwise import api
    status, got = api.get(SimpleNamespace(ledger=_ledger(tmp_path)), "/api/v1/breakdown",
                          "by=cache&metrics=ttft_ms_p50,requests")
    assert status == 200
    assert {r["cache"]: (r["ttft_ms_p50"], r["requests"]) for r in got["rows"]} == {"hit": (400, 4),
                                                                                   "miss": (2000, 3)}


def test_a_schema_17_ledger_gains_the_column_without_rewriting_its_rows(tmp_path):
    assert SCHEMA_VERSION == 18
    path = tmp_path / "v17.db"
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE entries (id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT, agent_id TEXT, provider TEXT, model TEXT, cause TEXT, legit INTEGER,
        prompt_tokens INTEGER, cached_tokens INTEGER, avoidable_tokens INTEGER,
        avoidable_cost REAL, task_success INTEGER, native_reason TEXT, classifier_version TEXT)""")
    for col, typ in _MIGRATIONS.items():
        if col != "ttft_ms":  # schema 17's columns
            conn.execute(f"ALTER TABLE entries ADD COLUMN {col} {typ}")
    conn.execute("INSERT INTO entries (session_id, cause, prompt_tokens, schema_version, recorded_at) "
                 "VALUES ('old', 'none', 10, 17, 1)")
    conn.commit()
    conn.close()
    Ledger(str(path)).close()
    assert sqlite3.connect(path).execute("SELECT session_id, ttft_ms, schema_version FROM entries").fetchall() == \
        [("old", None, 17)]


def test_the_html_report_shows_it_and_embeds_what_report_json_prints(tmp_path, capsys):
    from prefixwise.cli import main
    from prefixwise.html_report import render
    led = _ledger(tmp_path)
    page = render(led)
    assert "Time to first token" in page and "400 ms" in page and "2,000 ms when not" in page
    assert main(["report", "--ledger", str(tmp_path / "l.db"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ttft"] == \
        {"hit": {"ms": 400, "requests": 3}, "miss": {"ms": 2000, "requests": 2}}


def test_until_leaves_later_streams_out(tmp_path, capsys):
    """`report --until` (and `--html`) time only the window the rest of the report counts."""
    from prefixwise.cli import main
    from prefixwise.html_report import report_data
    from prefixwise.metrics import ttft_by_cache
    led = _ledger(tmp_path)
    with sqlite3.connect(tmp_path / "l.db") as conn:  # the hits were recorded long ago, the misses now
        conn.execute("UPDATE entries SET recorded_at = 1000 WHERE cached_tokens >= 1000")
    hits = {"hit": {"ms": 400, "requests": 3}}
    assert ttft_by_cache(led, None, 2000) == hits
    assert ttft_by_cache(led, 2000, None) == {"miss": {"ms": 2000, "requests": 2}}
    assert report_data(led, None, None, until=2000)["ttft"] == hits
    assert main(["report", "--ledger", str(tmp_path / "l.db"), "--until", "2000", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ttft"] == hits
