"""#296: public helpers for one price rate (PriceTable.rate) and for the learned cache lifetime from a ledger path
(lifetime.from_ledger), checked against the private behaviour they expose, so the numbers match exactly."""

import os
import sqlite3

import pytest

from prefixwise import lifetime
from prefixwise.ledger import Ledger, LedgerEntry
from prefixwise.pricing import PriceTable

N = 1_000_000  # tokens of the part priced: its USD is then its rate


def prompt_sizes(rates):
    lp = rates.get("long_prompt")
    return [4 * N] + ([int(lp["above_prompt_tokens"]) + 4 * N] if lp else [])


def anthropic(prompt, part, n=N):
    """An Anthropic usage of `prompt` prompt tokens, `n` of them in `part`, the rest uncached input."""
    usage = {"input_tokens": prompt, "output_tokens": 0, "cache_read_input_tokens": 0,
             "cache_creation_input_tokens": 0, "cache_creation": {"ephemeral_5m_input_tokens": 0,
                                                                  "ephemeral_1h_input_tokens": 0}}
    if part == "cache_read":
        usage["cache_read_input_tokens"] = n
    elif part in ("5m", "1h"):
        usage["cache_creation_input_tokens"] = n
        usage["cache_creation"][f"ephemeral_{part}_input_tokens"] = n
    elif part == "output":
        usage["output_tokens"] = n
        return usage
    usage["input_tokens"] = prompt - n if part != "input" else prompt
    return usage


def openai(prompt, part, n=N):
    details = {"cached_tokens": 0}
    usage = {"input_tokens": prompt, "output_tokens": 0, "input_tokens_details": details}
    if part == "cache_read":
        details["cached_tokens"] = n
    elif part in ("30m", "12h"):
        details["cache_write_tokens"] = n
        details["cache_write_tokens_details"] = {"ttl_30m_tokens": n if part == "30m" else 0,
                                                 "ttl_12h_tokens": n if part == "12h" else 0}
    elif part == "output":
        usage["output_tokens"] = n
    return usage


def priced(prices, model, provider, usage, part, prompt):
    parts = prices.request_cost_parts(model, provider, usage)
    if parts is None:
        return None
    key = {"5m": "cache_write", "1h": "cache_write", "30m": "cache_write", "12h": "cache_write"}.get(part, part)
    tokens = prompt if part == "input" else N
    return parts[key] * 1e6 / tokens


def cases():
    prices = PriceTable.load("")
    for model, rates in sorted(prices.models.items()):
        provider = rates.get("provider")
        if provider not in ("anthropic", "openai"):
            continue
        shape = anthropic if provider == "anthropic" else openai
        lifetimes = ("5m", "1h") if provider == "anthropic" else ("30m", "12h")
        for prompt in prompt_sizes(rates):
            for part in ("input", "output", "cache_read") + lifetimes:
                yield model, provider, shape, part, prompt


@pytest.mark.parametrize("model,provider,shape,part,prompt", list(cases()))
def test_rate_is_what_a_request_is_priced_at(model, provider, shape, part, prompt):
    prices = PriceTable.load("")
    kind, life = (part, None) if part in ("input", "output", "cache_read") else ("cache_write", part)
    assert prices.rate(model, kind, prompt, life) == pytest.approx(
        priced(prices, model, provider, shape(prompt, part), part, prompt), rel=1e-12)


def test_an_endpoint_premium_and_the_long_tier_apply():
    prices = PriceTable.load("")
    base = prices.rate("claude-sonnet-5-5", "cache_write", lifetime="1h")
    assert base == 4.0
    assert prices.rate("us.anthropic.claude-sonnet-5-5", "cache_write", lifetime="1h") == pytest.approx(4.0 * 1.1)
    assert prices.rate("gpt-5.6-terra", "cache_write", 300_000, "12h") == 10.0  # above 272K
    assert prices.rate("gpt-5.6-terra", "cache_write", 1000, "12h") == 5.0


def test_a_single_write_count_and_rates_a_row_lacks():
    prices = PriceTable.load("")
    assert prices.rate("claude-sonnet-5-5", "cache_write") == 2.5  # no cache_write: the 5-minute rate (#244)
    assert prices.rate("gpt-5.6-terra", "cache_write") == 2.5 == prices.rate("gpt-5.6-terra", "cache_write",
                                                                                lifetime="30m")
    assert prices.rate("claude-sonnet-5-5", "cache_write", lifetime="30m") is None
    assert prices.rate("gpt-5.6-terra", "cache_write", lifetime="1h") is None
    # "5m" on an OpenAI row, which has one write rate: that rate, its 30-minute one, not None
    assert prices.rate("gpt-5.6-terra", "cache_write", lifetime="5m") == prices.rate("gpt-5.6-terra", "cache_write",
                                                                                     lifetime="30m") == 2.5
    assert prices.rate("no-such-model", "input") is None


def test_input_string_rates_read_as_the_input_rate(tmp_path):
    f = tmp_path / "p.json"
    f.write_text('{"models": {"my-model": {"input": 1.5, "output": 3, "cache_read": 0.15, "cache_write": "input"}}}')
    prices = PriceTable.load(str(f))
    assert prices.rate("my-model", "cache_write") == 1.5 == prices.rate("my-model", "cache_write", lifetime="30m")
    assert prices.rate("my-model", "cache_write", lifetime="12h") == 1.5  # no 12-hour rate: its 30-minute one


@pytest.mark.parametrize("kind,life", [("tokens", None), ("input", "1h"), ("cache_write", "24h"),
                                       ("cache_read", "5m")])
def test_a_wrong_kind_or_lifetime_is_refused(kind, life):
    with pytest.raises(ValueError):
        PriceTable.load("").rate("claude-sonnet-5-5", kind, lifetime=life)


def evidence_rows(led):
    for i in range(5):
        led.record(LedgerEntry(session_id="l", agent_id="a", provider="openai", model="gpt-5.6-terra", cause="none",
                               prompt_tokens=5000, cached_tokens=4096, avoidable_tokens=0, avoidable_cost=None,
                               gap_seconds=600.0, lifetime_evidence=1), at=100 + i)
    for i in range(5):
        led.record(LedgerEntry(session_id="l", agent_id="a", provider="openai", model="gpt-5.6-terra",
                               cause="routing_miss", prompt_tokens=5000, cached_tokens=0, avoidable_tokens=0,
                               avoidable_cost=None, gap_seconds=1800.0, lifetime_evidence=0), at=200 + i)


def test_from_ledger_takes_a_path_and_gives_what_an_open_ledger_gives(tmp_path):
    path = tmp_path / "ledger.db"
    led = Ledger(str(path))
    evidence_rows(led)
    led.flush()
    opened = lifetime.from_ledger(led)
    assert opened and lifetime.from_ledger(str(path)) == opened == lifetime.from_ledger(path)
    assert lifetime.from_ledger(path, since=200) == lifetime.from_ledger(led, since=200)
    led.close()


def test_from_a_path_nothing_is_written(tmp_path):
    """Opening a Ledger creates and migrates the file; from_ledger on a path does neither: the file's bytes are
    the same after. (SQLite may leave the WAL's -wal and -shm files beside it, as every reader of a WAL database
    can; they hold no change.)"""
    path = tmp_path / "ledger.db"
    led = Ledger(str(path))
    evidence_rows(led)
    led.close()
    before, data = sorted(p.name for p in tmp_path.iterdir()), path.read_bytes()
    os.chmod(path, 0o444)  # and a file the caller may not write is read
    try:
        assert lifetime.from_ledger(path)
    finally:
        os.chmod(path, 0o644)
    assert path.read_bytes() == data
    assert {p.name for p in tmp_path.iterdir()} <= set(before) | {"ledger.db-wal", "ledger.db-shm"}


def test_a_missing_ledger_is_not_created(tmp_path):
    path = tmp_path / "none.db"
    with pytest.raises(FileNotFoundError):
        lifetime.from_ledger(path)
    assert not path.exists()


def test_a_path_with_characters_a_uri_escapes(tmp_path):
    folder = tmp_path / "my ledgers?#%"
    folder.mkdir()
    led = Ledger(str(folder / "ledger.db"))
    evidence_rows(led)
    led.close()
    assert lifetime.from_ledger(folder / "ledger.db")


def test_a_ledger_without_the_evidence_column_says_so(tmp_path):
    path = tmp_path / "old.db"
    sqlite3.connect(path).execute("CREATE TABLE entries (id INTEGER PRIMARY KEY, provider TEXT)").connection.commit()
    with pytest.raises(sqlite3.OperationalError):
        lifetime.from_ledger(path)


def test_a_path_with_question_mark_and_hash_is_read_by_reader_and_from_ledger(tmp_path):
    """`?` and `#` in a ledger's path are part of the file's name, not a URI query or fragment: Ledger.reader()
    and from_ledger on the path both read that file, and nothing is created beside it."""
    folder = tmp_path / "a?b#c"
    folder.mkdir()
    path = folder / "led?ger#1.db"
    led = Ledger(str(path))
    evidence_rows(led)
    led.flush()
    with led.reader() as conn:
        assert conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 10
    assert lifetime.from_ledger(str(path)) == lifetime.from_ledger(led) != {}
    led.close()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a?b#c"]
