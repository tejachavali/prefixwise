"""#295: the 30-minute / 12-hour split of OpenAI's cache writes is kept in the ledger (cache_write_12h_tokens,
schema 16), so a reader no longer has to work it back from cost_cache_write. NULL, not 0, when the usage gives no
split, and on older rows."""

import json
import sqlite3

import pytest

from prefixwise.collector import Collector
from prefixwise.gateway_import import read_log, replay
from prefixwise.ledger import _MIGRATIONS, SCHEMA_VERSION, Ledger
from prefixwise.pricing import PriceTable, write_12h_reported
from prefixwise.records import TurnRecord
from prefixwise.sinks import ClickHouseSink, JSONLSink

T = PriceTable.load("")
SPLIT = {"ttl_30m_tokens": 20_000, "ttl_12h_tokens": 30_000}
RESP = {"input_tokens": 300_000, "output_tokens": 1_800,
        "input_tokens_details": {"cached_tokens": 140_000, "cache_write_tokens": 50_000,
                                 "cache_write_tokens_details": SPLIT}}
CHAT = {"prompt_tokens": 300_000, "completion_tokens": 1_800,
        "prompt_tokens_details": {"cached_tokens": 140_000, "cache_write_tokens": 50_000,
                                  "cache_write_tokens_details": SPLIT}}


def unsplit(usage):
    key = "input_tokens_details" if "input_tokens" in usage else "prompt_tokens_details"
    details = {k: v for k, v in usage[key].items() if k != "cache_write_tokens_details"}
    return {**usage, key: details}


def ingest(usage, api="responses", provider="openai", model="gpt-6-sol"):
    c = Collector(Ledger(":memory:"), T)
    rec = TurnRecord(provider=provider, api=api, model=model, session_id="s", agent_id="a", request_id="r1",
                     usage=usage)
    return c.ingest(TurnRecord.from_dict(rec.to_dict()))[1]


@pytest.mark.parametrize("usage,api", [(RESP, "responses"), (CHAT, "chat")], ids=["responses", "chat"])
def test_the_split_is_recorded(usage, api):
    entry = ingest(usage, api)
    assert (entry.cache_write_tokens, entry.cache_write_12h_tokens) == (50_000, 30_000)


@pytest.mark.parametrize("usage,api", [(unsplit(RESP), "responses"), (unsplit(CHAT), "chat")],
                         ids=["responses", "chat"])
def test_no_split_is_null_not_zero(usage, api):
    entry = ingest(usage, api)
    assert entry.cache_write_tokens == 50_000 and entry.cache_write_12h_tokens is None


def test_a_split_with_no_12_hour_writes_is_zero():
    usage = {**RESP, "input_tokens_details": {**RESP["input_tokens_details"],
                                              "cache_write_tokens_details": {"ttl_30m_tokens": 50_000,
                                                                             "ttl_12h_tokens": 0}}}
    assert ingest(usage).cache_write_12h_tokens == 0


def test_the_count_is_what_pricing_reads():
    # capped at the writes reported, as pricing caps it (#205)
    over = {**RESP, "input_tokens_details": {**RESP["input_tokens_details"],
                                             "cache_write_tokens_details": {"ttl_12h_tokens": 90_000}}}
    assert write_12h_reported("openai", over) == 50_000
    assert write_12h_reported("anthropic", {"input_tokens": 10, "cache_creation_input_tokens": 5}) is None
    assert write_12h_reported("gemini", {"promptTokenCount": 10}) is None
    assert write_12h_reported("openai", {}) is None


def test_an_anthropic_row_has_none():
    usage = {"input_tokens": 100, "output_tokens": 1, "cache_read_input_tokens": 0,
             "cache_creation_input_tokens": 3000}
    assert ingest(usage, "messages", "anthropic", "claude-sonnet-5-5").cache_write_12h_tokens is None


def test_it_is_stored_and_read_back(tmp_path):
    path = tmp_path / "l.db"
    c = Collector(Ledger(str(path)), T)
    for i, usage in enumerate((RESP, unsplit(RESP))):
        rec = TurnRecord(provider="openai", api="responses", model="gpt-6-sol", session_id=f"s{i}", agent_id="a",
                         request_id=f"r{i}", usage=usage)
        c.ingest(TurnRecord.from_dict(rec.to_dict()))
    c.ledger.close()
    rows = sqlite3.connect(path).execute(
        "SELECT cache_write_tokens, cache_write_12h_tokens, schema_version FROM entries ORDER BY id").fetchall()
    assert rows == [(50_000, 30_000, SCHEMA_VERSION), (50_000, None, SCHEMA_VERSION)]


def test_an_imported_gateway_log_records_it(tmp_path):
    log = tmp_path / "gateway.jsonl"
    log.write_text(json.dumps({"start_time": 1_762_900_000, "end_time": 1_762_900_002,
                               "request": {"model": "gpt-6-sol", "instructions": "Be careful. " * 300, "input": "hi"},
                               "response": {"id": "resp_1", "object": "response", "model": "gpt-6-sol",
                                            "output": [], "usage": RESP}}) + "\n")
    entries, bad = read_log(log)
    assert bad == 0
    replay(entries, str(tmp_path / "import.db"), prices="")
    got = sqlite3.connect(tmp_path / "import.db").execute(
        "SELECT cache_write_tokens, cache_write_12h_tokens FROM entries").fetchall()
    assert got == [(50_000, 30_000)]


def test_a_schema_15_ledger_gains_the_column_without_rewriting_its_rows(tmp_path):
    assert SCHEMA_VERSION == 18
    path = tmp_path / "v15.db"
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE entries (id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT, agent_id TEXT, provider TEXT, model TEXT, cause TEXT, legit INTEGER,
        prompt_tokens INTEGER, cached_tokens INTEGER, avoidable_tokens INTEGER,
        avoidable_cost REAL, task_success INTEGER, native_reason TEXT, classifier_version TEXT)""")
    for col, typ in _MIGRATIONS.items():
        if col not in ("cache_write_12h_tokens", "tag", "ttft_ms"):  # schema 15's columns
            conn.execute(f"ALTER TABLE entries ADD COLUMN {col} {typ}")
    conn.execute("INSERT INTO entries (session_id, provider, cause, prompt_tokens, cache_write_tokens, "
                 "schema_version, recorded_at) VALUES ('old', 'openai', 'none', 300000, 50000, 15, 1)")
    conn.commit()
    conn.close()
    led = Ledger(str(path))
    led.close()
    rows = sqlite3.connect(path).execute(
        "SELECT session_id, cache_write_tokens, cache_write_12h_tokens, schema_version FROM entries").fetchall()
    assert rows == [("old", 50_000, None, 15)]


def test_the_jsonl_sink_writes_it_only_with_a_value(tmp_path):
    out = tmp_path / "rows.jsonl"
    sink = JSONLSink(str(out))
    for usage in (RESP, unsplit(RESP)):
        sink.record(ingest(usage), at=1.0)
    sink.close()
    first, second = (json.loads(line) for line in out.read_text().splitlines())
    assert first["cache_write_12h_tokens"] == 30_000 and "cache_write_12h_tokens" not in second


def test_the_clickhouse_row_carries_it_only_with_a_value():
    assert ClickHouseSink.row(ingest(RESP), at=1.0)["cache_write_12h_tokens"] == 30_000
    assert "cache_write_12h_tokens" not in ClickHouseSink.row(ingest(unsplit(RESP)), at=1.0)
