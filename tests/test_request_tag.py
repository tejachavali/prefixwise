"""A request's tag (X-Prefixwise-Tag, #394): what the request is part of (an experiment, a prompt version, a rollout),
beside whose it is (its owner, tests/test_owner_labels.py). One header, one column, and `report --by tag`.
"""

import json
import random
import sqlite3

import pytest

from prefixwise.ledger import _MIGRATIONS, SCHEMA_VERSION, Ledger, LedgerEntry
from prefixwise.pricing import PriceTable
from prefixwise.proxy import PrefixwiseProxy
from prefixwise.records import RecordError, TurnRecord

BODY = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


def _tags(ledger, columns="tag"):
    ledger.flush()
    with ledger.reader() as c:
        return [tuple(r) if "," in columns else r[0] for r in c.execute(f"SELECT {columns} FROM entries ORDER BY id")]


def test_the_proxy_records_the_tag_beside_the_owner():
    p = PrefixwiseProxy(mock=True, ledger_path=":memory:")
    p.handle("openai", BODY, {"X-Prefixwise-Tag": "prompt-v2", "X-Prefixwise-Team": "search"})
    p.handle("openai", BODY, {"x-prefixwise-tag": "rollout_10.pct"})
    p.handle("openai", BODY, {})
    assert _tags(p.ledger, "tag, team") == [("prompt-v2", "search"), ("rollout_10.pct", None), (None, None)]


@pytest.mark.parametrize("bad", ["two words", "x" * 65, "a/b", "", "tag:x"])
def test_a_tag_that_is_not_a_plain_label_is_dropped_and_the_request_still_recorded(bad):
    p = PrefixwiseProxy(mock=True, ledger_path=":memory:")
    p.handle("openai", BODY, {"X-Prefixwise-Tag": bad})
    assert _tags(p.ledger) == [None]


def test_the_tag_does_not_split_a_conversation_or_change_its_verdict():
    """Two turns of one conversation, a rollout moving it from one tag to the next: still one conversation."""
    def causes(tags):
        p = PrefixwiseProxy(mock=True, ledger_path=":memory:")
        messages = [{"role": "system", "content": "Be careful. " * 800}, {"role": "user", "content": "one"}]
        for tag in tags:
            p.handle("openai", {"model": "gpt-5.6", "messages": messages},
                     {"x-prefixwise-session-id": "s", **({"x-prefixwise-tag": tag} if tag else {})})
            messages = [*messages, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]
        return _tags(p.ledger, "cause, cached_tokens, avoidable_tokens")
    assert causes(["v1", "v2", "v2"]) == causes([None, None, None])


def test_wrap_records_the_tag_and_does_not_send_it_to_the_provider():
    openai = pytest.importorskip("openai")
    from test_owner_labels import _Upstream

    import prefixwise
    from prefixwise.sdk import Recorder
    up, rec = _Upstream(), Recorder(":memory:")
    client = prefixwise.wrap(openai.OpenAI(base_url=up.url, api_key="sk-test"), recorder=rec)
    client.chat.completions.create(model="gpt-5.6", messages=BODY["messages"],
                                   extra_headers={"X-Prefixwise-Tag": "prompt-v2", "X-Other": "kept"})
    up.server.shutdown()
    assert _tags(rec.ledger) == ["prompt-v2"]
    assert "x-prefixwise-tag" not in up.headers[0] and up.headers[0]["x-other"] == "kept"


def test_the_litellm_proxys_client_header_is_the_tag():
    pytest.importorskip("litellm")
    from test_litellm_callback import _kwargs, _response, _Spy

    from prefixwise.litellm_callback import PrefixwiseCallback
    from prefixwise.sdk import Recorder
    usage = {"prompt_tokens": 10, "completion_tokens": 1}
    kw = _kwargs()
    kw["litellm_params"]["proxy_server_request"] = {"headers": {"X-Prefixwise-Tag": "prompt-v2"}}
    kw["litellm_params"]["metadata"] = {"user_api_key_team_id": "team-1"}
    spy = _Spy()
    PrefixwiseCallback(recorder=spy)._record(kw, _response(usage), None, None)
    assert spy.calls[0][3]["owner"] == {"team": "team-1", "org": None, "project": None, "tag": "prompt-v2"}
    rec = Recorder(":memory:")
    PrefixwiseCallback(recorder=rec)._record(kw, _response(usage), None, None)
    assert _tags(rec.ledger, "tag, team") == [("prompt-v2", "team-1")]


def test_an_imported_log_line_names_its_tag_in_its_headers_or_its_own_field(tmp_path):
    from test_gateway_import import T0, _body, _response

    from prefixwise.gateway_import import read_log, replay
    rng = random.Random(7)
    log = tmp_path / "g.jsonl"
    log.write_text("\n".join(json.dumps(
        {"start_time": T0 + 60 * i, "latency_ms": 500, "request": _body(rng, "openai", 1, 1, None),
         "response": _response("openai", i, 2_000, 0), **extra}) for i, extra in enumerate(
             [{"headers": {"X-Prefixwise-Tag": "v1"}, "tag": "ignored"}, {"tag": "v2"}, {"tag": ["a", "b"]}, {}])))
    entries, _ = read_log(log)
    replay(entries, str(tmp_path / "l.db"))
    got = sqlite3.connect(tmp_path / "l.db").execute("SELECT tag FROM entries ORDER BY recorded_at").fetchall()
    assert got == [("v1",), ("v2",), (None,), (None,)]


# -- across the wire ----------------------------------------------------------------------------------------------------

def _wire(headers, fail=False):
    p = PrefixwiseProxy(mock=True, ledger_path=":memory:")
    name = "ingest_failure" if fail else "ingest"
    seen, real = [], getattr(p.collector, name)
    setattr(p.collector, name, lambda rec: (seen.append(json.loads(json.dumps(rec.to_dict()))), real(rec))[1])
    if fail:
        p.record_failure(p.prepare("openai", BODY, headers), 502, error="upstream_unreachable")
    else:
        p.handle("openai", BODY, headers)
    [wire] = seen
    return wire


@pytest.mark.parametrize("fail", [False, True])
def test_the_tag_reaches_a_collector_elsewhere_on_a_judged_turn_and_on_a_failure(fail):
    from prefixwise.collector import Collector
    wire = _wire({"X-Prefixwise-Tag": "prompt-v2"}, fail)
    assert "tag" not in wire and "tag:prompt-v2" in wire["blocks"][0]["volatile"]
    led = Ledger(":memory:")
    Collector(led, PriceTable.load()).ingest_many([wire])
    assert _tags(led) == ["prompt-v2"]


def test_a_malformed_tag_or_one_sent_as_a_record_field_is_refused():
    wire = _wire({})
    with pytest.raises(RecordError):
        TurnRecord.from_dict({**wire, "tag": "x"})
    wire["blocks"][0]["volatile"].append("tag:two words")
    with pytest.raises(RecordError):
        TurnRecord.from_dict(wire)


# -- reading it back ----------------------------------------------------------------------------------------------------

def _ledger(tmp_path):
    led = Ledger(str(tmp_path / "l.db"))
    for tag, avoidable in (("v1", 800), ("v1", 100), ("v2", 50), (None, 300)):
        led.record(LedgerEntry(session_id="s", agent_id="a", provider="openai", model="gpt-5.6", cause="volatile_system",
                               prompt_tokens=1000, cached_tokens=0, avoidable_tokens=avoidable, avoidable_cost=None,
                               legit=False, tag=tag))
    led.flush()
    return led


def test_report_by_tag_shows_each_tag_and_the_rows_with_none(tmp_path, capsys):
    from prefixwise.cli import main
    _ledger(tmp_path)
    assert main(["report", "--ledger", str(tmp_path / "l.db"), "--by", "tag"]) == 0
    out = capsys.readouterr().out
    assert "v1" in out and "v2" in out and "(no tag)" in out and "(none)" not in out


def test_the_api_groups_and_filters_by_tag(tmp_path):
    from types import SimpleNamespace

    from prefixwise import api
    server = SimpleNamespace(ledger=_ledger(tmp_path))
    status, got = api.get(server, "/api/v1/breakdown", "by=tag&metrics=avoidable_tokens")
    assert status == 200 and {r["tag"]: r["avoidable_tokens"] for r in got["rows"]} == {"v1": 900, "v2": 50, None: 300}
    status, got = api.get(server, "/api/v1/breakdown", "by=cause&metrics=requests&tag=v1")
    assert status == 200 and [r["requests"] for r in got["rows"]] == [2]


def test_a_schema_16_ledger_gains_the_column_without_rewriting_its_rows(tmp_path):
    assert SCHEMA_VERSION == 18
    path = tmp_path / "v16.db"
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE entries (id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT, agent_id TEXT, provider TEXT, model TEXT, cause TEXT, legit INTEGER,
        prompt_tokens INTEGER, cached_tokens INTEGER, avoidable_tokens INTEGER,
        avoidable_cost REAL, task_success INTEGER, native_reason TEXT, classifier_version TEXT)""")
    for col, typ in _MIGRATIONS.items():
        if col not in ("tag", "ttft_ms"):  # schema 16's columns
            conn.execute(f"ALTER TABLE entries ADD COLUMN {col} {typ}")
    conn.execute("INSERT INTO entries (session_id, cause, prompt_tokens, schema_version, recorded_at) "
                 "VALUES ('old', 'none', 10, 16, 1)")
    conn.commit()
    conn.close()
    Ledger(str(path)).close()
    assert sqlite3.connect(path).execute("SELECT session_id, tag, schema_version FROM entries").fetchall() == \
        [("old", None, 16)]
