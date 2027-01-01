"""Python reads against authenticated serve/collect subprocesses and the raw v1 HTTP API."""

from contextlib import closing
from http.client import IncompleteRead
from unittest.mock import patch
from urllib.parse import urlencode

import pytest

from prefixwise.auth import Principal
from prefixwise.client import Client, ClientError
from prefixwise.ledger import Ledger, LedgerEntry
from test_auth import Server, TOKENS, scoped_keys


class OrgReader:
    """The server's test plugin: key files alone cannot bind a key to an org."""

    def authenticate(self, request):
        if request.headers.get("X-Prefixwise-Token") == "test-org-reader":
            return Principal("reader", frozenset({"read"}), org="east")


MODEL = "fast + slow/α?#&org=west%"
SESSION = "chat:1+test@site"
RID = "step!$&'()*+,;=:@-._~"


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    root = tmp_path_factory.mktemp("read-client")
    path = str(root / "ledger.db")
    with closing(Ledger(path)) as ledger:
        def record(at, rid, session, org, **fields):
            ledger.record(LedgerEntry(request_id=rid, session_id=session, org=org, agent_id="reader",
                                      provider="test", model=MODEL, api="chat", task_id="job", edge="test/1",
                                      avoidable_cost=None, **fields), at=at)

        record(100, RID, SESSION, "east", cause="none", prompt_tokens=100, cached_tokens=100,
               avoidable_tokens=0, cost=0.01)
        record(3600, "two", SESSION, "east", cause="tool_reserialize", prompt_tokens=100, cached_tokens=0,
               avoidable_tokens=80, legit=False, team="a+b", project="x & y", detail="whitespace_only",
               tag="v1/canary")
        record(4000, "three", SESSION, "west", cause="none", prompt_tokens=0, cached_tokens=0,
               avoidable_tokens=0, status=503, error="unavailable")
        record(90000, "four", "other", "west", cause="none", prompt_tokens=100, cached_tokens=100,
               avoidable_tokens=0)
    proxy = Server(root, "--ledger", path, "--keys-file", str(scoped_keys(root)),
                   "--auth-plugin", "test_read_client:OrgReader")
    try:
        yield proxy
    finally:
        proxy.stop()


@pytest.fixture
def client(server):
    return Client(server.url, token=TOKENS["read"])


def raw(server, path, token=TOKENS["read"]):
    status, data, _ = server.request("GET", "/api/v1" + path, token=token)
    assert status == 200
    return data


def test_ledger_reports(server, client):
    assert client.index() == raw(server, "")
    assert client.metrics() == raw(server, "/metrics")
    assert client.summary() == raw(server, "/summary")
    assert client.breakdown() == raw(server, "/breakdown")
    assert client.timeseries() == raw(server, "/timeseries")
    assert client.prices() == raw(server, "/prices")
    fixes = client.fixes()
    assert fixes == raw(server, "/fixes")
    assert fixes["recommendations"][0]["predicted_savings_tokens"] == 80
    assert fixes["recommendations"][0]["predicted_savings_usd"] is None
    assert client.findings(since=100, until=4000) == raw(server, "/findings?since=100&until=4000")


def test_selection_windows_and_grouping(server, client):
    summary = client.summary(metrics=["requests_all", "cache_hit_rate", "cost_usd"], since=3600, until=4000)
    assert summary == raw(server, "/summary?since=3600&until=4000&metrics=requests_all,cache_hit_rate,cost_usd")
    assert summary["summary"] == {"requests_all": 1, "cache_hit_rate": 0, "cost_usd": None}
    recent = client.summary(metrics="requests_all", since="1h")
    assert recent == raw(server, "/summary?metrics=requests_all&since=1h") == {"summary": {"requests_all": None}}
    groups = client.breakdown(by="team", metrics=["requests_all"], filters={"org": "east"},
                              order="-requests_all", limit=2, since=0, until=90000)
    assert groups == raw(server, "/breakdown?by=team&org=east&order=-requests_all&limit=2"
                                 "&metrics=requests_all&since=0&until=90000")
    assert {r["team"] for r in groups["rows"]} == {None, "a+b"}
    hours = client.timeseries(bucket="hour", metrics="requests_all,prompt_tokens", filters={"status": 200},
                              order="-hour", limit=1, since=100.5, until=90000)
    assert hours == raw(server, "/timeseries?bucket=hour&metrics=requests_all,prompt_tokens&status=200"
                                "&order=-hour&limit=1&since=100.5&until=90000")
    assert hours["rows"] == [{"hour": "1970-01-01T01:00Z", "requests_all": 1, "prompt_tokens": 100}]


def test_filter_vocabulary_and_query_encoding(server, client):
    filters = {"cause": "tool_reserialize", "session": SESSION, "agent": "reader", "model": MODEL,
               "provider": "test", "task": "job", "api": "chat", "status": 200, "detail": "whitespace_only",
               "team": "a+b", "org": "east", "project": "x & y", "edge": "test/1", "tag": "v1/canary"}
    assert set(filters) | {"error"} == set(client.metrics()["filters"])
    selected = client.requests(filters=filters, since=100, until=4000)
    assert selected == raw(server, "/requests?since=100&until=4000&" + urlencode(filters))
    assert [r["request_id"] for r in selected["requests"]] == ["two"]
    for name in filters:
        absent = 404 if name == "status" else ""
        assert client.summary(metrics="requests_all", filters={name: absent})["summary"]["requests_all"] is None
    failed = client.summary(filters={"error": "unavailable"}, metrics="requests_failed")
    assert failed["summary"] == {"requests_failed": 1}
    with pytest.raises(ValueError):  # the server would silently ignore a misspelled filter
        client.requests(filters={"organisation": "east"})


def test_paging_and_identifiers(server, client):
    page = client.requests(limit=2)
    assert page == raw(server, "/requests?limit=2")
    assert [r["request_id"] for r in page["requests"]] == ["four", "three"]
    rest = client.requests(limit=2, before=page["next_before"])
    assert rest == raw(server, f'/requests?limit=2&before={page["next_before"]}')
    assert rest["next_before"] is None
    assert client.requests(before=0) == {"requests": [], "next_before": None}
    assert client.requests(limit=0) == raw(server, "/requests?limit=0")
    assert client.request(RID) == raw(server, "/requests/" + RID) == {"request": rest["requests"][1]}
    assert client.session_turns() == raw(server, "/sessions/latest/turns")
    turns = client.session_turns(SESSION, since=3600)
    assert turns == raw(server, f"/sessions/{SESSION}/turns?since=3600")
    assert [(r["turn"], r["hit_rate"]) for r in turns["turns"]] == [(2, 0), (3, None)]


@pytest.mark.parametrize("bad_id", ["", ".", "..", "one/", "a/b", "a?b", "#b", "a%2Fb", "a b", "a\\b", "α", "a\n"])
def test_unaddressable_identifiers_are_rejected_before_sending(monkeypatch, client, bad_id):
    monkeypatch.setattr(client, "_request", lambda *a, **kw: pytest.fail("sent ambiguous identifier"))
    for method in (client.request, client.session_turns):
        with pytest.raises(ValueError):
            method(bad_id)


def test_org_scope_and_failures(server):
    token = "test-org-reader"
    reader = Client(server.url, token=token)
    assert reader.summary() == raw(server, "/summary", token)
    assert reader.summary(metrics="requests_all")["summary"] == {"requests_all": 2}
    assert reader.request(RID) == raw(server, "/requests/" + RID, token)
    assert reader.session_turns() == reader.session_turns(SESSION) == raw(server, "/sessions/latest/turns", token)
    assert [r["org"] for r in reader.session_turns()["turns"]] == ["east", "east"]
    for status, call in [
        (401, Client(server.url, token="test-invalid").index),
        (403, Client(server.url, token=TOKENS["ingest"]).metrics),
        (403, lambda: reader.requests(filters={"org": "west"})),
        (403, reader.findings), (403, reader.fixes),
        (404, lambda: reader.request("four")), (404, lambda: reader.session_turns("other")),
        (404, lambda: reader.request(SESSION)), (404, lambda: reader.session_turns(RID)),
        (400, lambda: reader.summary(metrics=["private-test-value"])),
        (400, lambda: reader.breakdown(by="bad-field")), (400, lambda: reader.timeseries(bucket="week")),
    ]:
        with pytest.raises(ClientError) as error:
            call()
        assert error.value.status == status
        assert error.value.args == (f"Prefixwise API returned HTTP {status}",)


@pytest.mark.parametrize("body", [b'{"secret":', b'\xffsecret', IncompleteRead(b"secret"), b'[]'])
def test_invalid_response_does_not_expose_the_body(client, body):
    with patch("http.client.HTTPConnection") as connection:
        response = connection.return_value.getresponse.return_value.__enter__.return_value
        response.status = 200
        if isinstance(body, Exception):
            response.read.side_effect = body
        else:
            response.read.return_value = body
        with pytest.raises(ValueError) as error:
            client.summary()
        assert error.value.args == ("invalid Prefixwise API response",)
        assert error.value.__context__ is None  # JSONDecodeError.doc and IncompleteRead.partial retain the body
        connection.return_value.close.assert_called_once()


def test_empty_collector(tmp_path):
    server = Server(tmp_path, "--keys-file", str(scoped_keys(tmp_path)), command="collect")
    try:
        client = Client(server.url, token=TOKENS["read"])
        assert client.summary() == raw(server, "/summary")
        selected = client.summary(metrics="requests_all,cache_hit_rate")
        assert selected == raw(server, "/summary?metrics=requests_all,cache_hit_rate")
        assert selected["summary"] == {"requests_all": None, "cache_hit_rate": None}
        assert client.breakdown()["rows"] == client.timeseries()["rows"] == []
        assert client.requests() == {"requests": [], "next_before": None}
        assert client.fixes() == raw(server, "/fixes")
        assert client.findings() == raw(server, "/findings")
        with pytest.raises(ClientError) as error:
            client.session_turns()
        assert error.value.status == 404
    finally:
        server.stop()
