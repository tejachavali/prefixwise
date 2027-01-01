"""JSON submissions use the existing v1 handlers, never a provider."""

import http.client
import json
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from prefixwise.client import Client, ClientError
from prefixwise.intake import Intake
from prefixwise.records import TurnRecord
from test_proxy import run_proxy, start

TOKEN = "private-test-token"
CURRENT = {"model": "m", "messages": [{"role": "system", "content": "Today is 2026-11-07."}]}
USAGE = {"prompt_tokens": 2000, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 1800}}
RECORD = TurnRecord(provider="openai", api="chat", model="m", session_id="s", agent_id="a",
                    request_id="r", usage=USAGE).to_dict()
COPY = {"start_time": 1700000000, "end_time": 1700000001, "request": CURRENT, "response": {"usage": USAGE}}


@pytest.fixture
def local(tmp_path):
    proxy, server, port = run_proxy(mock=True, ledger_path=str(tmp_path / "test.db"), collector_url="")
    proxy.auth_token = TOKEN
    try:
        yield proxy, Client(f"http://127.0.0.1:{port}", token=TOKEN)
    finally:
        server.shutdown()
        server.server_close()
        proxy.close()


def test_explain_task_and_check_scenario(local):
    proxy, client = local
    previous = {"model": "m", "messages": [{"role": "system", "content": "Today is 2026-11-06."}]}
    offline = client.explain(previous, CURRENT)["explanation"]
    assert offline["cause"] == "volatile_system" and offline["offline"]
    assert offline["cached_tokens"] is None
    measured = client.explain(CURRENT, CURRENT, current_usage=USAGE)["explanation"]
    assert not measured["offline"] and measured["cached_tokens"] == 1800
    unknown = client.explain(CURRENT, CURRENT, current_usage={"prompt_tokens": 2000})["explanation"]
    assert unknown["cause"] == "unknown" and unknown["legit"] is None
    proxy.check_mode = True
    assert client.set_scenario(" demo ") == {"ok": True, "scenario": "demo"}
    assert proxy.default_session == "demo"
    assert client.set_task_outcome("t?α", False) == {"ok": True, "task_id": "t?α", "success": False}
    with proxy.ledger.reader() as conn:
        assert tuple(conn.execute("SELECT task_id, success FROM tasks").fetchone()) == ("t?α", 0)
        assert conn.execute("SELECT count(*) FROM entries").fetchone()[0] == 0
    assert proxy.posts_seen == 0


def test_collector_reports_rejections_and_queue_pressure(local):
    proxy, client = local
    proxy.collect_only = True
    proxy.intake = Intake(proxy.collector, hmac_key=b"", window=60, queue_size=1)
    result = client.ingest([RECORD, RECORD, {"version": 99}])
    assert result["accepted"] == result["duplicates"] == 1
    assert [r["index"] for r in result["rejected"]] == [2]
    assert client.copies(COPY) == {"queued": 1, "dropped": 0, "rejected": 0}
    assert client.copies([COPY, {}]) == {"queued": 0, "dropped": 1, "rejected": 1}
    with proxy.ledger.reader() as conn:
        assert conn.execute("SELECT count(*) FROM entries").fetchone()[0] == 1  # queued is not committed


def test_refused_submissions_have_no_side_effects(local, monkeypatch):
    proxy, client = local
    sent = []
    request = http.client.HTTPConnection.request

    def capture(conn, method, path, **kwargs):
        sent.append((method, path, json.loads(kwargs["body"])))
        return request(conn, method, path, **kwargs)

    monkeypatch.setattr(http.client.HTTPConnection, "request", capture)
    with pytest.raises(ClientError) as error:
        client.set_scenario("not-check")
    assert error.value.status == 404 and proxy.default_session == "default"
    proxy.intake = Intake(proxy.collector, hmac_key=b"")
    proxy.auth_token = "different-token"
    for submit, args in [(client.set_task_outcome, ("t", True)), (client.explain, (None, CURRENT)),
                         (client.ingest, ([RECORD],)), (client.copies, (COPY,))]:
        with pytest.raises(ClientError) as error:
            submit(*args)
        assert error.value.status == 401
    assert sent == [("POST", "/api/v1/check/scenario", {"name": "not-check"}),
                    ("POST", "/api/v1/tasks", {"task_id": "t", "success": True}),
                    ("POST", "/api/v1/explain", {"previous": None, "current": CURRENT}),
                    ("POST", "/api/v1/ingest", {"records": [RECORD]}), ("POST", "/api/v1/copies", COPY)]
    assert proxy.intake.stats()["received"] == 0
    with proxy.ledger.reader() as conn:
        assert conn.execute("SELECT count(*) FROM tasks").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM entries").fetchone()[0] == 0


def test_invalid_inputs_never_reach_transport(monkeypatch):
    client = Client("http://127.0.0.1", token=TOKEN)
    monkeypatch.setattr(client, "_request", lambda *a, **kw: pytest.fail("unexpected send"))
    for submit in (lambda: client.set_task_outcome("", True), lambda: client.set_task_outcome("t", 1),
                   lambda: client.explain("/file", CURRENT), lambda: client.explain(None, []),
                   lambda: client.explain(None, CURRENT, current_usage="unknown"),
                   lambda: client.ingest([{}] * 1001), lambda: client.ingest(["/file"]),
                   lambda: client.copies("/file"), lambda: client.copies([{"size": float("nan")}]),
                   lambda: client.set_scenario(" "), lambda: client.set_scenario("x" * 201)):
        with pytest.raises(ValueError):
            submit()


@pytest.fixture(scope="module")
def wire():
    sent = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            sent.append((self.path, self.headers["Content-Type"], self.headers["X-Prefixwise-Token"], body))
            self.wfile.write(self.server.reply)

        def do_GET(self):
            self.wfile.write(self.server.reply)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        try:
            yield Client(f"http://127.0.0.1:{start(server)}", token=TOKEN, timeout=2), server, sent
        finally:
            server.shutdown()


ACCEPTED = b"HTTP/1.0 202 Accepted\r\n\r\n"
OK = b"HTTP/1.0 200 OK\r\n\r\n"


def test_single_post_even_on_redirect_disconnect_or_bad_response(wire, monkeypatch, capsys):
    client, server, sent = wire
    private = "private-payload"
    monkeypatch.setattr(http.client.HTTPConnection, "debuglevel", 1)
    for reply, failure in [(ACCEPTED + b'{"queued":1,"dropped":0,"rejected":0,"extra":1.25}', None),
                           (OK + b"{}", ClientError),
                           (b"HTTP/1.0 307 Redirect\r\nLocation: /private-payload\r\n\r\n", ClientError),
                           (b"HTTP/1.0 503 Failed\r\n\r\nprivate-payload", ClientError),
                           (ACCEPTED + b"private-payload", ValueError), (ACCEPTED + b"[]", ValueError),
                           (b"private-payload\r\n", OSError), (b"", OSError)]:
        server.reply = reply
        sent.clear()
        if failure is None:
            assert client.copies({"label": private}) == {"queued": 1, "dropped": 0, "rejected": 0, "extra": 1.25}
        else:
            with pytest.raises(failure) as error:
                client.copies({"label": private})
            if failure is ClientError:
                assert error.value.status == int(reply.split()[1])
            assert error.value.__context__ is None  # no retained raw status line or JSONDecodeError.doc
            text = "".join(traceback.format_exception(error.value))
            assert private not in text and TOKEN not in text
        assert sent == [("/api/v1/copies", "application/json", TOKEN, {"label": private})]
    logs = "".join(capsys.readouterr())
    assert TOKEN not in logs and private not in logs


@pytest.mark.parametrize("number", [b"NaN", b"Infinity", b"-Infinity", b"1e400", b"-1e400"])
def test_nonfinite_json_is_not_an_acknowledgement(wire, number):
    client, server, sent = wire
    for fields in (b'"queued":' + number, b'"queued":1,"extra":[' + number + b']'):
        server.reply = ACCEPTED + b'{' + fields + b',"dropped":0,"rejected":0}'
        sent.clear()
        with pytest.raises(ValueError) as error:
            client.copies(COPY)
        assert len(sent) == 1 and error.value.__context__ is None


@pytest.mark.parametrize("method,args,body", [
    ("copies", (COPY,), b'{}'),
    ("copies", (COPY,), b'{"queued":0,"queu\\u0065d":1,"dropped":0,"rejected":0}'),
    ("copies", (COPY,), b'{"queued":1,"dropped":0,"rejected":0,"extra":{"n":2,"n":2}}'),
    ("copies", (COPY,), b'{"queued":true,"dropped":0,"rejected":0}'),
    ("copies", (COPY,), b'{"queued":1.0,"dropped":0,"rejected":0}'),
    ("copies", (COPY,), b'{"queued":2,"dropped":-1,"rejected":0}'),
    ("copies", (COPY,), b'{"queued":1,"dropped":0,"rejected":1}'),
    ("copies", (COPY,), b'{"queued":1,"dropped":0,"rejected":0,"error":"private-payload"}'),
    ("ingest", ([RECORD],), b'{"accepted":1,"duplicates":0}'),
    ("ingest", ([RECORD],), b'{"accepted":0,"duplicates":0,"rejected":[]}'),
    ("ingest", ([RECORD],), b'{"accepted":0,"duplicates":0,"rejected":[{"index":1,"error":"bad"}]}'),
    ("ingest", ([RECORD, RECORD],), b'{"accepted":0,"duplicates":0,"rejected":'
                                   b'[{"index":0,"error":"bad"},{"index":0,"error":"bad"}]}'),
    ("set_task_outcome", ("t", False), b'{"ok":true,"task_id":"t","success":0}'),
    ("set_task_outcome", ("t", True), b'{"ok":true,"task_id":"other","success":true}'),
    ("set_scenario", ("demo",), b'{"ok":false,"scenario":"demo"}'),
    ("set_scenario", ("demo",), b'{"ok":true,"scenario":"other"}'),
    ("explain", (None, CURRENT), b'{"explanation":{}}'),
    ("explain", (None, CURRENT), b'{"explanation":{"cause":"unknown","offline":false}}'),
])
def test_malformed_or_contradictory_reply_is_not_success(wire, method, args, body):
    client, server, sent = wire
    server.reply = (ACCEPTED if method == "copies" else OK) + body
    sent.clear()
    with pytest.raises(ValueError) as error:
        getattr(client, method)(*args)
    assert len(sent) == 1 and error.value.__context__ is None
    assert "private-payload" not in str(error.value)


def test_get_still_requires_200_and_no_submission_fields(wire):
    client, server, _ = wire
    server.reply = OK + b'{"apps":["demo"]}'
    assert client.discover() == {"apps": ["demo"]}
    server.reply = ACCEPTED + b'{"apps":["demo"]}'
    with pytest.raises(ClientError) as error:
        client.discover()
    assert error.value.status == 202
