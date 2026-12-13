"""The copy intake: a gateway sends a copy of each call after it ends; Prefixwise judges it as the proxy would.

Three seams: `gateway_import.Replay` (the one path the log importer and the intake share: events in the
order of their own times, on their own clock), the HTTP intake on `prefixwise collect`
(`POST /api/v1/copies`, `/health`), and the end-to-end check that a conversation sent through
`prefixwise serve` and the same calls sent as copies get the same causes."""

import json
import random
import time

from prefixwise.gateway_import import Replay, entry_of
from prefixwise.ledger import Ledger
from prefixwise.proxy import PrefixwiseProxy
from test_gateway_import import T0, _response
from test_invariants import _append_turn, _body


def _pipeline(path):
    """A pipeline proxy as the importer builds one: no network, no setting from the environment."""
    return PrefixwiseProxy(ledger_path=path, mock=False, upstream_url="http://gateway-log.invalid", hmac_key=b"",
                           engine="", kv_events="", fixes=(), otel="", collector_url="", azure_deployments="")


def _causes(path):
    with Ledger(path).reader() as conn:
        return [r[0] for r in conn.execute("SELECT cause FROM entries ORDER BY id")]


def _overlap():
    """Two calls of one conversation: a long one (T0 to T0+8) and a short one sent while it ran (T0+5 to T0+6)."""
    rng = random.Random(3)
    body = _body(rng, "openai", 3, 2, None)
    nxt = _append_turn(body)
    long = entry_of({"timestamp": T0, "duration_ms": 8000, "request": body, "headers": {"x-session-id": "c"},
                     "response": _response("openai", 1, 20_000, 0)})
    short = entry_of({"timestamp": T0 + 5, "duration_ms": 1000, "request": nxt, "headers": {"x-session-id": "c"},
                      "response": _response("openai", 2, 20_400, 0)})
    return long, short


def test_copies_held_together_are_judged_in_the_order_of_their_own_times(tmp_path):
    long, short = _overlap()
    replay = Replay(_pipeline(str(tmp_path / "r.db")))
    replay.add(short, hold_until=10.0)  # arrived first: it ended first
    replay.add(long, hold_until=10.0)
    replay.run(until=9.0)
    assert replay.stats["imported"] == 0  # both still held
    replay.run(until=10.0)
    replay.close()
    # As `import gateway` judges the same log: the short call was sent while the long one ran.
    assert _causes(str(tmp_path / "r.db")) == ["first_write", "unknown"]
    assert replay.stats["late"] == 0


def test_a_copy_older_than_one_already_judged_is_counted_late_and_still_judged(tmp_path):
    long, short = _overlap()
    replay = Replay(_pipeline(str(tmp_path / "r.db")))
    replay.add(short, hold_until=0.0)
    replay.run(until=1.0)
    replay.add(long, hold_until=1.0)  # its copy came after the window: the long call started earlier
    replay.run(until=2.0)
    replay.close()
    assert replay.stats["imported"] == 2
    assert replay.stats["late"] == 1
    assert len(_causes(str(tmp_path / "r.db"))) == 2


def test_a_replay_in_progress_leaves_wall_time_to_the_rest_of_the_process(tmp_path):
    long, short = _overlap()
    replay = Replay(_pipeline(str(tmp_path / "r.db")))
    replay.add(long, hold_until=0.0)
    replay.add(short, hold_until=100.0)  # holds the replay at the long call's start: mid-replay, on 2025's clock
    replay.run(until=1.0)
    live = PrefixwiseProxy(ledger_path=str(tmp_path / "live.db"), mock=True, hmac_key=b"", engine="", kv_events="",
                           fixes=(), otel="", collector_url="", azure_deployments="")
    before = time.time()
    live.handle("openai", {"model": "gpt-5", "messages": [{"role": "user", "content": "hi"}]},
                {"x-prefixwise-session-id": "now"})
    live.ledger.flush()
    live.close()
    with Ledger(str(tmp_path / "live.db")).reader() as conn:
        (recorded_at,) = conn.execute("SELECT recorded_at FROM entries").fetchone()
    assert recorded_at >= before - 1
    replay.run(until=100.0)
    replay.close()
    assert _causes(str(tmp_path / "r.db")) == ["first_write", "unknown"]


# -- the HTTP intake on `prefixwise collect` ----------------------------------------------------------------

import signal
import threading
import urllib.error
import urllib.request

import pytest

from prefixwise.intake import Intake
from prefixwise.proxy import PrefixwiseHTTPServer, make_handler


def _collector(tmp_path, token=None, **intake):
    """A collector as `prefixwise collect` builds it, with its intake."""
    proxy = PrefixwiseProxy(ledger_path=str(tmp_path / "c.db"), mock=True, hmac_key=b"", engine="", kv_events="",
                            fixes=(), otel="", collector_url="", azure_deployments="")
    proxy.collect_only = True
    proxy.auth_token = token
    proxy.intake = Intake(proxy.collector, hmac_key=b"", **intake)
    server = PrefixwiseHTTPServer(("127.0.0.1", 0), make_handler(proxy))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return proxy, server, f"http://127.0.0.1:{server.server_address[1]}"


def _http(url, data=None, headers=None, method=None):
    req = urllib.request.Request(url, data=data, method=method or ("POST" if data is not None else "GET"),
                                 headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _copy(entry_line):
    return json.dumps(entry_line).encode()


def _lines():
    """Two turns of one conversation as a gateway copies them (the `import gateway` line shape)."""
    rng = random.Random(5)
    body = _body(rng, "openai", 3, 2, None)
    nxt = _append_turn(body)
    return [{"start_time": T0, "end_time": T0 + 1, "request": body, "response": _response("openai", 1, 20_000, 0),
             "request_headers": {"x-prefixwise-session-id": "s1"}},
            {"start_time": T0 + 30, "end_time": T0 + 31, "request": nxt,
             "response": _response("openai", 2, 20_400, 19_000), "request_headers": {"x-prefixwise-session-id": "s1"}}]


def _wait(cond, seconds=10.0):
    end = time.time() + seconds
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


@pytest.mark.parametrize("encoding", ["array", "ndjson", "one"])
def test_copies_are_accepted_at_once_and_judged_as_the_importer_judges_them(tmp_path, encoding):
    proxy, server, url = _collector(tmp_path, window=0.05)
    try:
        lines = _lines()
        if encoding == "array":
            bodies = [json.dumps(lines).encode()]
        elif encoding == "ndjson":
            bodies = ["\n".join(json.dumps(x) for x in lines).encode()]
        else:
            bodies = [json.dumps(x).encode() for x in lines]
        for data in bodies:
            status, reply = _http(url + "/api/v1/copies", data, {"Content-Type": "application/json"})
            assert status == 202 and reply["dropped"] == 0
        assert _wait(lambda: proxy.intake.stats()["judged"] == 2)
        proxy.ledger.flush()
        with proxy.ledger.reader() as conn:
            rows = conn.execute("SELECT session_id, cause, edge, recorded_at FROM entries ORDER BY id").fetchall()
        assert [(r[0], r[1]) for r in rows] == [("s1", "first_write"), ("s1", "none")]
        assert rows[0][2].startswith("prefixwise-intake/")
        assert [r[3] for r in rows] == [T0 + 1, T0 + 31]  # each at its own end time
    finally:
        server.shutdown()
        proxy.intake.close()


def test_a_full_intake_drops_and_counts_and_says_so_in_health(tmp_path):
    proxy, server, url = _collector(tmp_path, window=60, queue_size=1)  # held a minute: the first fills it
    try:
        lines = _lines()
        status, reply = _http(url + "/api/v1/copies", json.dumps(lines).encode())
        assert status == 202 and reply == {"queued": 1, "dropped": 1, "rejected": 0}
        status, health = _http(url + "/health")
        assert health["intake"]["dropped"] == 1 and health["intake"]["held"] == 1
    finally:
        server.shutdown()
        proxy.intake.close(timeout=0)


def test_a_copy_without_a_body_response_or_start_is_rejected_and_counted(tmp_path):
    proxy, server, url = _collector(tmp_path, window=0.05)
    try:
        status, reply = _http(url + "/api/v1/copies", json.dumps([{"request": {}}, 7]).encode())
        assert status == 202 and reply == {"queued": 0, "dropped": 0, "rejected": 2}
        status, reply = _http(url + "/api/v1/copies", b"{not json")
        assert status == 400
        assert proxy.intake.stats()["rejected"] == 2
    finally:
        server.shutdown()
        proxy.intake.close()


def test_the_intake_takes_the_collectors_token(tmp_path):
    proxy, server, url = _collector(tmp_path, token="s3cret", window=0.05)
    try:
        assert _http(url + "/api/v1/copies", json.dumps(_lines()).encode())[0] == 401
        status, _ = _http(url + "/api/v1/copies", json.dumps(_lines()).encode(), {"X-Prefixwise-Token": "s3cret"})
        assert status == 202
    finally:
        server.shutdown()
        proxy.intake.close()


def test_a_proxy_has_no_intake(tmp_path):
    proxy = PrefixwiseProxy(ledger_path=":memory:", mock=True, hmac_key=b"", engine="", kv_events="", fixes=(),
                            otel="", collector_url="", azure_deployments="")
    server = PrefixwiseHTTPServer(("127.0.0.1", 0), make_handler(proxy))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        status, reply = _http(f"http://127.0.0.1:{server.server_address[1]}/api/v1/copies", b"[]")
        assert status == 404 and "prefixwise collect" in reply["error"]["message"]
    finally:
        server.shutdown()


# -- the same calls through `prefixwise serve` and as copies through `prefixwise collect` -------------------

import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import prefixwise


def _start(args, tmp_path, name, env_extra=None, command=None, deadline=30.0):
    """A `prefixwise` server subprocess and its URL, once its banner names the port. One that misses the deadline
    dumps every thread's stack (faulthandler, on SIGABRT) into its output before it is stopped, and the assertion
    carries that output, so a slow start shows where it was stuck."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PREFIXWISE_")}
    env.update({"PYTHONPATH": str(Path(prefixwise.__file__).resolve().parents[1]), "PYTHONFAULTHANDLER": "1",
                **(env_extra or {})})
    out = open(tmp_path / f"{name}.out", "w+")
    argv = command or [sys.executable, "-m", "prefixwise", *args, "--port", "0",
                       "--ledger", str(tmp_path / f"{name}.db")]
    proc = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=tmp_path)
    started = time.time()
    while time.time() < started + deadline:
        out.seek(0)
        m = re.search(r"on http://127\.0\.0\.1:(\d+)", out.read())
        if m:
            return proc, f"http://127.0.0.1:{m.group(1)}"
        assert proc.poll() is None, (tmp_path / f"{name}.out").read_text()
        time.sleep(0.05)
    proc.send_signal(signal.SIGABRT)  # faulthandler writes each thread's stack, then the process ends
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    raise AssertionError(f"did not start within {deadline:g} s (alive the whole time); its output and stacks:\n"
                         + (tmp_path / f"{name}.out").read_text())


def test_a_server_that_does_not_start_in_time_is_reported_with_its_output_and_stack(tmp_path):
    # One run of the full suite under load hit "did not start" with the process alive and nothing else to go on.
    # A server that misses the deadline is now asked for every thread's stack (faulthandler) before it is stopped.
    hung = [sys.executable, "-c", "import time; print('booting', flush=True); time.sleep(60)"]
    with pytest.raises(AssertionError) as raised:
        _start([], tmp_path, "hung", command=hung, deadline=2.0)
    message = str(raised.value)
    assert "did not start within 2" in message
    assert "booting" in message
    assert "most recent call first" in message and 'File "<string>", line 1' in message


def _sorted_keys(body):
    """As a gateway that writes JSON with sorted keys sends it (#313)."""
    return json.loads(json.dumps(body, sort_keys=True))


def _conversation():
    """(provider, path, session, body) per call: an Anthropic conversation whose gateway writes sorted keys and
    moves its cache_control marker to the newest message each turn (#313), with a system edit, a tool added and
    a model switch; and an OpenAI one, interleaved, with a date in its system prompt changing and a history edit."""
    cc = {"type": "ephemeral"}
    system = [{"cache_control": cc, "text": "You are helpful. " * 200, "type": "text"}]
    tools = [{"name": "read", "description": "Read a file. " * 40, "input_schema": {"type": "object"}}]

    def anthropic(n, system=system, tools=tools, model="claude-haiku-5-5"):
        msgs = []
        for i in range(1, n + 1):
            last = i == n
            msgs.append({"role": "user", "content": [{"cache_control": cc, "text": f"q{i} " * 50, "type": "text"}]
                         if last else f"q{i} " * 50})
            if not last:
                msgs.append({"role": "assistant", "content": [{"text": f"a{i} " * 50, "type": "text"}]})
        return _sorted_keys({"model": model, "max_tokens": 8, "system": system, "tools": tools, "messages": msgs})

    edited = [{"cache_control": cc, "text": "You are careful. " * 200, "type": "text"}]
    more_tools = tools + [{"name": "write", "description": "Write a file. " * 40, "input_schema": {"type": "object"}}]

    def openai(n, day="2026-12-10", edit=False):
        msgs = [{"role": "system", "content": f"Today is {day}. " + "Be brief. " * 300}]
        for i in range(1, n + 1):
            msgs.append({"role": "user", "content": ("Q" if edit and i == 1 else "q") + f"{i} " * 60})
            if i < n:
                msgs.append({"role": "assistant", "content": f"a{i} " * 60})
        return {"model": "gpt-5", "messages": msgs}

    a, o = ("anthropic", "/v1/messages", "conv-a"), ("openai", "/v1/chat/completions", "conv-o")
    return [(*a, anthropic(1)), (*o, openai(1)), (*a, anthropic(2)), (*o, openai(2)), (*a, anthropic(3)),
            (*a, anthropic(4, system=edited)), (*o, openai(3, day="2026-12-11")), (*a, anthropic(5, system=edited)),
            (*o, openai(4, day="2026-12-11")), (*a, anthropic(6, system=edited, tools=more_tools)),
            (*o, openai(5, day="2026-12-11", edit=True)),
            (*a, anthropic(7, system=edited, tools=more_tools, model="claude-sonnet-5-5"))]


def _turns(path):
    with sqlite3.connect(path) as conn:
        return [tuple(r) for r in conn.execute(
            "SELECT session_id, model, cause, detail, legit, prompt_tokens, cached_tokens, avoidable_tokens "
            "FROM entries ORDER BY id")]


def test_copies_through_the_intake_get_the_causes_the_proxy_gave(tmp_path):
    serve, serve_url = _start(["serve", "--mock"], tmp_path, "serve")
    collect, collect_url = _start(["collect"], tmp_path, "collect", {"PREFIXWISE_INTAKE_WINDOW": "0.2"})
    try:
        copies = []
        for provider, path, session, body in _conversation():
            headers = {"Content-Type": "application/json", "x-prefixwise-session-id": session}
            start = time.time()
            status, response = _http(serve_url + path, json.dumps(body).encode(), headers)
            assert status == 200, response
            copies.append({"start_time": start, "end_time": time.time(), "provider": provider, "status": status,
                           "request": body, "response": response, "request_headers": headers})
        random.Random(1).shuffle(copies)  # sent in any order, in one batch: put back in order by their own times
        status, reply = _http(collect_url + "/api/v1/copies", json.dumps(copies).encode())
        assert status == 202 and reply == {"queued": len(copies), "dropped": 0, "rejected": 0}
        assert _wait(lambda: _http(collect_url + "/health")[1]["intake"]["judged"] == len(copies))
    finally:
        for p in (serve, collect):
            p.terminate()
            p.wait(30)
    proxied, copied = _turns(str(tmp_path / "serve.db")), _turns(str(tmp_path / "collect.db"))
    assert len(proxied) == len(copies)
    assert copied == proxied
    causes = [t[2] for t in proxied]
    # The #313 case: the marker moved on and the gateway wrote sorted keys: a hit, not a change.
    assert causes[2] == causes[4] == "none"
    assert {"first_write", "system_edit", "tool_catalog_change", "model_switch"} <= set(causes)


# -- review findings ----------------------------------------------------------------------------------------

def _rows(proxy):
    proxy.ledger.flush()
    with proxy.ledger.reader() as conn:
        return conn.execute("SELECT cause, status, error FROM entries ORDER BY id").fetchall()


def test_closing_judges_the_copies_still_held(tmp_path):
    proxy, server, url = _collector(tmp_path, window=60)  # held a minute: only closing judges them
    try:
        assert _http(url + "/api/v1/copies", json.dumps(_lines()).encode())[1]["queued"] == 2
        proxy.intake.close()
        assert [r[0] for r in _rows(proxy)] == ["first_write", "none"]
        assert proxy.intake.stats()["held"] == 0
        assert _http(url + "/api/v1/copies", json.dumps(_lines()).encode())[1] == {
            "queued": 0, "dropped": 2, "rejected": 0}  # closed: dropped and counted, never held
    finally:
        server.shutdown()


def test_a_close_that_stops_waiting_judges_nothing_after_it_returns(tmp_path):
    proxy, server, url = _collector(tmp_path, window=60)
    try:
        many = [dict(x, request_headers={"x-prefixwise-session-id": f"s{i}"}) for i in range(150) for x in _lines()]
        assert _http(url + "/api/v1/copies", json.dumps(many).encode())[1]["queued"] == 300
        proxy.intake.close(timeout=0)
        after = len(_rows(proxy))
        time.sleep(0.3)
        assert len(_rows(proxy)) == after  # the ledger can be closed now: nothing more is written
    finally:
        server.shutdown()


def test_a_failed_call_with_a_text_error_body_is_a_failure_row(tmp_path):
    proxy, server, url = _collector(tmp_path, window=0.05)
    try:
        failed = dict(_lines()[0], status=502, response="Bad Gateway")
        assert _http(url + "/api/v1/copies", json.dumps([failed]).encode())[1]["queued"] == 1
        assert _wait(lambda: proxy.intake.stats()["failed"] == 1)
        assert _rows(proxy) == [(None, 502, "http_502")]
    finally:
        server.shutdown()
        proxy.intake.close()


def test_a_byte_order_mark_is_not_a_malformed_body(tmp_path):
    proxy, server, url = _collector(tmp_path, window=0.05)
    try:
        status, reply = _http(url + "/api/v1/copies", b"\xef\xbb\xbf" + json.dumps(_lines()).encode())
        assert status == 202 and reply["queued"] == 2
    finally:
        server.shutdown()
        proxy.intake.close()


# -- for a gateway that shows the results to its own customers (Nasiko's router) ----------------------------

def test_a_copys_owner_and_agent_labels_make_it_queryable_per_customer(tmp_path):
    proxy, server, url = _collector(tmp_path, window=0.05)
    try:
        a1, a2 = _lines()  # acme: two turns of one conversation (first_write, then a hit)
        acme = {"org": "acme", "team": "search", "project": "assist", "agent_id": "planner", "task_id": "t-1",
                "session_id": "s-acme", "request_headers": {}}  # top-level fields, as a gateway may log them
        g, _ = _lines()  # globex: the headers the proxy reads
        g = {**g, "start_time": T0 + 60, "end_time": T0 + 61,
             "request_headers": {"X-Prefixwise-Org": "globex", "X-Prefixwise-Session-Id": "s-globex",
                                 "X-Prefixwise-Agent-Id": "coder", "X-Prefixwise-Task-Id": "t-9"}}
        copies = [{**a1, **acme}, {**a2, **acme}, g]
        assert _http(url + "/api/v1/copies", json.dumps(copies).encode())[1]["queued"] == 3
        assert _wait(lambda: proxy.intake.stats()["judged"] == 3)
        proxy.ledger.flush()
        rows = _http(url + "/api/v1/requests?org=acme")[1]["requests"]
        assert {(r["session_id"], r["agent_id"], r["task_id"], r["team"], r["project"]) for r in rows} == \
            {("s-acme", "planner", "t-1", "search", "assist")} and len(rows) == 2
        by_cause = _http(url + "/api/v1/breakdown?by=cause&org=acme&metrics=requests")[1]["rows"]
        assert sorted((r["cause"], r["requests"]) for r in by_cause) == [("first_write", 1), ("none", 1)]
        assert _http(url + "/api/v1/summary?org=globex&metrics=requests")[1]["summary"]["requests"] == 1
        rows = _http(url + "/api/v1/requests?org=globex")[1]["requests"]
        assert [(r["session_id"], r["agent_id"], r["task_id"], r["cause"]) for r in rows] == \
            [("s-globex", "coder", "t-9", "first_write")]
    finally:
        server.shutdown()
        proxy.intake.close()


def test_a_session_in_the_request_body_wins_over_the_copys_own_field():
    from prefixwise.intake import copy_entry
    a, _ = _lines()
    e = copy_entry({**a, "request": {**a["request"], "session_id": "from-body"}, "session_id": "from-copy",
                    "request_headers": {}})
    assert "x-prefixwise-session-id" not in e["headers"]  # the proxy reads the body's, as it does live


@pytest.mark.parametrize("field, header, edge", [
    ("my-router/1.4.0", None, "my-router/1.4.0"),
    (None, "my-router", "my-router"),                   # a version is optional
    ("my router", "my-router/2", "my-router/2"),        # the field is not one: the header is
    ("prefixwise-proxy/0.16.0", None, None),            # Prefixwise's own edges are not a sender's to take
    ("litellm/1.113.2", "import-gateway", None),
    (7, None, None),
])
def test_a_copy_names_its_edge_or_is_recorded_as_the_intake(field, header, edge):
    from prefixwise.intake import EDGE, copy_entry
    a, _ = _lines()
    raw = {**a, "request_headers": {**a["request_headers"], **({"X-Prefixwise-Edge": header} if header else {})}}
    if field is not None:
        raw["edge"] = field
    e = copy_entry(raw)
    assert e["edge"] == (edge or EDGE)
    assert "x-prefixwise-edge" not in e["headers"]


def test_the_senders_edge_is_the_rows_edge(tmp_path):
    proxy, server, url = _collector(tmp_path, window=0.05)
    try:
        a, b = _lines()
        assert _http(url + "/api/v1/copies", json.dumps([{**a, "edge": "my-router/1.4.0"}, b]).encode())[0] == 202
        assert _wait(lambda: proxy.intake.stats()["judged"] == 2)
        proxy.ledger.flush()
        with proxy.ledger.reader() as conn:
            edges = [r[0] for r in conn.execute("SELECT edge FROM entries ORDER BY id")]
        assert edges[0] == "my-router/1.4.0" and edges[1].startswith("prefixwise-intake/")
    finally:
        server.shutdown()
        proxy.intake.close()


# -- second review: late copies, the bound under load, sizes, error lines, stderr --------------------------

def _shared(session, t, write, read=0):
    """A call of an Anthropic session whose system prompt (marked) other sessions share."""
    body = {"model": "claude-haiku-5-5", "max_tokens": 8,
            "system": [{"type": "text", "text": "You are careful. " * 300, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": f"hello from {session}"}]}
    response = {"id": f"msg_{session}", "type": "message", "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 20, "cache_read_input_tokens": read, "cache_creation_input_tokens": write,
                          "output_tokens": 2}}
    return entry_of({"start_time": t, "end_time": t + 2, "request": body, "response": response,
                     "request_headers": {"x-prefixwise-session-id": session}})


def _details(path):
    with Ledger(path).reader() as conn:
        return {r[0]: (r[1], r[2]) for r in conn.execute("SELECT session_id, detail, evidence FROM entries")}


def test_in_order_the_later_session_is_told_it_did_not_reuse_the_shared_prefix(tmp_path):
    replay = Replay(_pipeline(str(tmp_path / "r.db")))
    replay.add(_shared("b", T0, 2000))
    replay.add(_shared("a", T0 + 10, 2000))
    replay.run()
    replay.close()
    d = _details(str(tmp_path / "r.db"))
    assert d["b"][0] is None and d["a"][0] == "shared_prefix_not_reused" and "sent 10 s earlier" in d["a"][1]


def test_a_late_copy_is_not_judged_by_calls_sent_after_it(tmp_path):
    replay = Replay(_pipeline(str(tmp_path / "r.db")))
    replay.add(_shared("a", T0 + 10, 2000), hold_until=0)
    replay.run(until=1)
    replay.add(_shared("b", T0, 2000), hold_until=1)  # sent 10 s before a, its copy came after a was judged
    replay.run(until=2)
    replay.add(_shared("c", T0 + 20, 2000), hold_until=2)
    replay.run(until=3)
    replay.close()
    d = _details(str(tmp_path / "r.db"))
    assert replay.stats["late"] == 1
    assert d["b"][0] is None  # nothing sent after it is "another session's request, sent earlier"
    # what c is compared with is the latest write before it (a's, 10 s earlier), not b's older one judged later
    assert d["c"][0] == "shared_prefix_not_reused" and "sent 10 s earlier" in d["c"][1]


def test_the_held_bound_holds_under_concurrent_senders(tmp_path):
    from prefixwise.intake import Intake
    collector = _pipeline(str(tmp_path / "c.db")).collector
    intake = Intake(collector, hmac_key=b"", window=0.3, queue_size=100)
    stop, worst = threading.Event(), [0]
    a, _ = _lines()

    def send(n):
        while not stop.is_set():
            intake.offer([dict(a, request_headers={"x-prefixwise-session-id": f"p{n}-{time.monotonic()}"})] * 5)

    def watch():  # what is really held: queued, plus taken by the judging thread and not yet recorded
        while not stop.is_set():
            # Under the intake's lock no copy is queued and none is let go, but the judging thread still moves
            # copies from the queue into the replay. Read the replay first: a copy moving between the two reads
            # is then missed, never counted twice (read the other way round, a batch on the move was counted in
            # both, and this watcher saw up to twice the bound that the intake kept).
            with intake._lock:
                held = intake._replay.stats["held"] + intake._queue.qsize()
                counted = intake._counts["held"]
            worst[0] = max(worst[0], held, counted)

    threads = [threading.Thread(target=send, args=(n,)) for n in range(8)] + [threading.Thread(target=watch)]
    for t in threads:
        t.start()
    time.sleep(1.5)
    stop.set()
    for t in threads:
        t.join()
    intake.close(timeout=0)
    assert 0 < worst[0] <= 100


def test_each_copy_counts_its_own_bytes(tmp_path):
    from prefixwise.intake import Intake
    collector = _pipeline(str(tmp_path / "c.db")).collector
    intake = Intake(collector, hmac_key=b"", window=60, max_bytes=200_000)
    a, b = _lines()
    big = dict(a, request={**a["request"], "padding": "x" * 300_000})  # larger than the bound by itself
    copies = [big] + [b] * 50
    out = intake.offer(copies)
    assert (out["queued"], out["dropped"]) == (50, 1)  # the big one, not a share of the small ones' room
    assert intake.stats()["held_bytes"] <= 200_000
    intake.close(timeout=0)


def test_a_line_that_is_not_an_error_and_has_no_response_is_still_skipped(tmp_path):
    from prefixwise.gateway_import import read_log
    a, _ = _lines()
    lines = [{**a, "status": "started", "response": None},      # a gateway's "started" line: not a request's end
             {**a, "status": "pending", "response": None},     # (written without a response field)
             {**a, "status": 503, "response": None},            # a failed call: a failure row
             {**a, "status": "error", "response": "upstream timed out"}]
    log = tmp_path / "g.jsonl"
    log.write_text("\n".join(json.dumps({k: v for k, v in x.items() if v is not None}) for x in lines))
    entries, bad = read_log(log)
    assert bad == 2 and [e["status"] for e in entries] == [503, 500]


def test_a_response_the_pipeline_cannot_read_is_not_echoed_to_stderr(tmp_path, capfd):
    a, _ = _lines()
    secret = "SECRET-PROMPT-TEXT"
    bad = entry_of({**a, "response": {"id": "x", "usage": {"prompt_tokens": secret, "completion_tokens": 1}}})
    replay = Replay(_pipeline(str(tmp_path / "r.db")))
    replay.add(bad)
    replay.run()
    replay.close()
    assert secret not in capfd.readouterr().err
