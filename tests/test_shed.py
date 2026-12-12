"""A turn shed under load: the edge kept its cheap facts (usage, timing, labels) and skipped the fingerprints.

An edge under pressure (prefixwise-edge's builder queue past its high-water mark) does not judge every turn: for a
sampled fraction it sends a record with no prompt blocks and `shed` set to the rate it was shedding at. The row keeps
the tokens and cost, so spend stays whole; its cause is `unknown`, said as "not judged: shed under load", and it is
left out of the unexplained share like any other turn that was not judged.
"""

import json

import pytest

from prefixwise.collector import Collector
from prefixwise.ledger import Ledger
from prefixwise.pricing import PriceTable
from prefixwise.records import RecordError, TurnRecord

USAGE = {"input_tokens": 100, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 0, "output_tokens": 20}


def _wire(rid="r1", shed=0.25, at=20.0, **extra):
    rec = TurnRecord(provider="anthropic", api="messages", model="claude-sonnet-4-5", session_id="s", agent_id="a",
                     request_id=rid, usage=dict(USAGE), shed=shed, sent_at=at, done_at=at + 1, **extra)
    return json.loads(json.dumps(rec.to_dict()))


def _judged(rid, text, usage, at=1.0):
    from prefixwise.proxy import PrefixwiseProxy
    blocks = PrefixwiseProxy(mock=True, collector_url="").fingerprinter.fingerprint_blocks(
        [("system", "be brief"), ("messages", {"role": "user", "content": text})])
    return TurnRecord(provider="anthropic", api="messages", model="claude-sonnet-4-5", session_id="s", agent_id="a",
                      request_id=rid, blocks=blocks, has_breakpoint=True, ttl_seconds=300.0, usage=usage,
                      sent_at=at, done_at=at + 1)


def _rows(led):
    led.flush()
    with led.reader() as c:
        c.row_factory = None
        return c.execute("SELECT cause, detail, evidence, prompt_tokens, cached_tokens, avoidable_tokens, cost, "
                         "error, team FROM entries ORDER BY id").fetchall()


def test_a_shed_record_crosses_the_wire():
    wire = _wire()
    assert wire["shed"] == 0.25 and wire["blocks"] == []
    rec = TurnRecord.from_dict(wire)
    assert rec.shed == 0.25 and not rec.failed


def test_a_record_that_was_not_shed_does_not_name_the_field():
    """Left out when None, so a collector from before it still reads every judged record."""
    rec = TurnRecord(provider="anthropic", api="messages", model="m", session_id="s", agent_id="a", request_id="r")
    assert "shed" not in rec.to_dict()


@pytest.mark.parametrize("bad", [0, 0.0, -0.5, 1.5, "0.5", True, float("nan")])
def test_a_shed_rate_outside_0_to_1_is_refused(bad):
    wire = _wire()
    wire["shed"] = bad
    with pytest.raises(RecordError):
        TurnRecord.from_dict(wire)


def test_a_shed_record_with_prompt_blocks_is_refused():
    """Shed means not fingerprinted: blocks on it would be a judged turn mislabelled."""
    wire = json.loads(json.dumps(_judged("r", "hi", USAGE).to_dict()))
    wire["shed"] = 0.5
    with pytest.raises(RecordError):
        TurnRecord.from_dict(wire)


def test_a_shed_turn_is_a_row_with_its_tokens_and_cost_and_no_verdict():
    led = Ledger(":memory:")
    col = Collector(led, PriceTable.load())
    out = col.ingest_many([_wire(shed=0.25)])
    assert out == {"accepted": 1, "duplicates": 0, "rejected": []}
    [(cause, detail, evidence, prompt, cached, avoidable, cost, error, _)] = _rows(led)
    assert (cause, detail, error) == ("unknown", "shed_under_load", None)
    assert (prompt, cached, avoidable) == (1000, 900, 0)
    assert cost is not None and cost > 0  # spend stays whole
    assert evidence.startswith("not judged: shed under load") and "25%" in evidence
    assert col.stats["shed"] == 1


def test_a_shed_turn_keeps_its_owner():
    led = Ledger(":memory:")
    Collector(led, PriceTable.load()).ingest_many([_wire(team="ml-platform")])
    assert _rows(led)[0][-1] == "ml-platform"


def test_a_shed_turn_is_not_compared_and_the_next_judged_turn_says_what_it_was_compared_with():
    """The shed turn leaves the conversation's state alone; the next judged turn is compared with the last turn that
    was judged, and its evidence says a turn between them was shed."""
    led = Ledger(":memory:")
    col = Collector(led, PriceTable.load())
    col.ingest(_judged("r1", "hi", {"input_tokens": 1000, "cache_read_input_tokens": 0,
                                    "cache_creation_input_tokens": 0, "output_tokens": 5}, at=10.0))
    col.ingest_many([_wire("r2")])
    col.ingest(_judged("r3", "hi", {"input_tokens": 0, "cache_read_input_tokens": 1000,
                                    "cache_creation_input_tokens": 0, "output_tokens": 5}, at=30.0))
    rows = _rows(led)
    assert rows[1][1] == "shed_under_load"
    assert rows[2][0] == "none" and "shed under load" in rows[2][2]
    col.ingest(_judged("r4", "hi", {"input_tokens": 0, "cache_read_input_tokens": 1000,
                                    "cache_creation_input_tokens": 0, "output_tokens": 5}, at=40.0))
    assert "shed under load" not in (_rows(led)[3][2] or "")  # said once, on the turn after the gap


def test_a_shed_turn_is_left_out_of_the_unexplained_share():
    from prefixwise.findings import unexplained_share
    led = Ledger(":memory:")
    col = Collector(led, PriceTable.load())
    col.ingest_many([_wire("r1"), _wire("r2")])
    led.flush()
    assert unexplained_share(led) is None  # no judged miss at all: nothing to share out


def test_replay_skips_a_shed_record():
    led = Ledger(":memory:")
    col = Collector(led, PriceTable.load())
    assert col.ingest_many([_wire()], replay=True)["accepted"] == 1
    assert _rows(led) == []


def test_the_note_reaches_the_next_judged_turn_when_the_shed_row_names_the_dated_model():
    """An edge that sheds reads the model from the answer (claude-sonnet-4-5-20250929); the judged turns name the
    model as requested (claude-sonnet-4-5). The note follows the session, not the model's spelling."""
    led = Ledger(":memory:")
    col = Collector(led, PriceTable.load())
    col.ingest(_judged("r1", "hi", {"input_tokens": 1000, "cache_read_input_tokens": 0,
                                    "cache_creation_input_tokens": 0, "output_tokens": 5}, at=10.0))
    wire = _wire("r2")
    wire["model"] = "claude-sonnet-4-5-20250929"
    col.ingest_many([wire])
    col.ingest(_judged("r3", "hi", {"input_tokens": 0, "cache_read_input_tokens": 1000,
                                    "cache_creation_input_tokens": 0, "output_tokens": 5}, at=30.0))
    assert "shed under load" in _rows(led)[2][2]


def test_the_report_says_turns_were_not_judged_because_they_were_shed(tmp_path, capsys):
    from prefixwise.cli import main
    path = str(tmp_path / "l.db")
    led = Ledger(path)
    col = Collector(led, PriceTable.load())
    col.ingest(_judged("r1", "hi", {"input_tokens": 1000, "cache_read_input_tokens": 0,
                                    "cache_creation_input_tokens": 0, "output_tokens": 5}, at=10.0))
    col.ingest_many([_wire("r2"), _wire("r3", at=21.0)])
    led.flush()
    main(["report", "--ledger", path])
    out = capsys.readouterr().out
    assert "Not judged: 2 requests shed under load" in out
    assert "Cause not determined" not in out  # they were not judged at all
