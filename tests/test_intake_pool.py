"""The copy intake across worker processes (`prefixwise collect --intake-workers N`).

One process keeps up with about 1,100 copies a second on one core (measured 2026-12-12, HTTP included). With N workers, each
conversation's copies go to one worker (by its session), which prepares and fingerprints them as the one-process
intake does; the records come back to the collector's process, which classifies them and writes the ledger. Every
hop is bounded: a copy that does not fit is dropped and counted, never waited for."""

import random
import time

import pytest

from prefixwise.collector import Collector
from prefixwise.intake import Intake
from prefixwise.intake_pool import IntakePool, partition_key
from prefixwise.ledger import Ledger
from prefixwise.pricing import PriceTable
from test_gateway_import import T0, _response
from test_invariants import _append_turn, _body


def _conversation(c, turns=4, provider="anthropic"):
    """One conversation's copies, turn by turn: the prompt grows, and each turn reads what the last one wrote."""
    rng = random.Random(c)
    body = _body(rng, provider, 2, 1, None)
    out, prompt = [], 20_000
    for i in range(turns):
        t = T0 + c * 0.001 + i * 10
        out.append({"provider": provider, "start_time": t, "end_time": t + 1, "status": 200, "request": body,
                    "request_headers": {"x-prefixwise-session-id": f"conv-{c}"},
                    "response": _response(provider, i, prompt, prompt - 400 if i else 0)})
        body, prompt = _append_turn(body), prompt + 400
    return out


def _copies(n):
    convs = [_conversation(c) for c in range(n)]
    return [copy for turn in zip(*convs) for copy in turn]  # interleaved, as a gateway sends them


def _rows(led):
    led.flush()
    with led.reader() as conn:
        return sorted(conn.execute("SELECT session_id, cause, prompt_tokens, cached_tokens FROM entries").fetchall())


def _settle(intake, n, timeout=60.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        s = intake.stats()
        if s["judged"] + s["failed"] + s["dropped"] >= n and s["held"] == 0:
            return s
        time.sleep(0.05)
    raise AssertionError(f"not settled: {intake.stats()}")


def test_a_conversation_always_goes_to_one_worker():
    a, b = _conversation(1), _conversation(2)
    assert len({partition_key(c) for c in a}) == 1
    assert partition_key(a[0]) != partition_key(b[0])
    # No session named anywhere: the opening of the conversation still keeps its copies together.
    for c in a:
        c["request_headers"] = {}
    assert len({partition_key(c) for c in a}) == 1


def test_workers_give_the_rows_one_process_gives(tmp_path):
    copies = _copies(12)
    one = Ledger(str(tmp_path / "one.db"))
    intake = Intake(Collector(one, PriceTable.load()), window=0.2, hmac_key=b"k")
    intake.offer(copies)
    _settle(intake, len(copies))
    intake.close()

    many = Ledger(str(tmp_path / "many.db"))
    pool = IntakePool(Collector(many, PriceTable.load()), workers=3, window=0.2, hmac_key=b"k")
    try:
        assert pool.offer(copies) == {"queued": len(copies), "dropped": 0, "rejected": 0}
        s = _settle(pool, len(copies))
    finally:
        pool.close()
    assert s["judged"] == len(copies) and s["dropped"] == 0
    assert _rows(many) == _rows(one)
    assert {r[1] for r in _rows(many)} >= {"first_write", "none"}


def test_a_full_pool_drops_and_counts_and_never_waits(tmp_path):
    led = Ledger(str(tmp_path / "l.db"))
    pool = IntakePool(Collector(led, PriceTable.load()), workers=2, window=5.0, queue_size=8, hmac_key=b"k")
    try:
        start = time.monotonic()
        out = pool.offer(_copies(10))  # 40 copies; 8 fit (4 a worker)
        assert time.monotonic() - start < 0.5
        assert out["queued"] + out["dropped"] == 40 and out["dropped"] >= 32
        s = pool.stats()
        assert s["received"] == 40 and s["dropped"] == out["dropped"]
    finally:
        pool.close(timeout=10)


def test_close_judges_what_is_held(tmp_path):
    led = Ledger(str(tmp_path / "l.db"))
    pool = IntakePool(Collector(led, PriceTable.load()), workers=2, window=30.0, hmac_key=b"k")
    copies = _copies(3)
    pool.offer(copies)
    pool.close(timeout=30)
    assert len(_rows(led)) == len(copies)


def test_a_copy_that_is_not_one_is_rejected_in_the_collectors_process(tmp_path):
    led = Ledger(str(tmp_path / "l.db"))
    pool = IntakePool(Collector(led, PriceTable.load()), workers=2, hmac_key=b"k")
    try:
        assert pool.offer([{"request": {}}, "not a copy"])["rejected"] == 2
        assert pool.stats()["rejected"] == 2
    finally:
        pool.close()


def test_one_worker_is_the_one_process_intake(tmp_path):
    from prefixwise.intake_pool import intake_for
    led = Ledger(str(tmp_path / "l.db"))
    intake = intake_for(Collector(led, PriceTable.load()), workers=1)
    try:
        assert isinstance(intake, Intake)
    finally:
        intake.close()


@pytest.mark.parametrize("bad", ["0", "-1", "x"])
def test_a_worker_count_that_is_not_one_is_refused(bad, monkeypatch):
    from prefixwise.intake_pool import workers_from
    with pytest.raises(ValueError):
        workers_from(bad)


def test_collect_takes_the_worker_count():
    from prefixwise.cli import build_parser
    args = build_parser().parse_args(["collect", "--intake-workers", "3"])
    assert args.intake_workers == "3"


def test_the_default_bound_lets_the_intake_judge_more_than_500_a_second():
    """At most QUEUE_SIZE / WINDOW copies a second can be judged: 1,000 held for 2 s capped it at 500."""
    from prefixwise import intake
    assert intake.QUEUE_SIZE / max(intake.WINDOW, 1e-9) >= 5_000


def test_otel_needs_one_process(tmp_path):
    with pytest.raises(ValueError):
        IntakePool(Collector(Ledger(str(tmp_path / "l.db")), PriceTable.load()), workers=2, otel="genai")
