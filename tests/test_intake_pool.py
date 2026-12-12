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
import os
import signal

from prefixwise.intake_pool import IntakePool, Partitioner, partition_key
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


def test_a_copy_that_is_not_one_is_rejected_and_counted(tmp_path):
    led = Ledger(str(tmp_path / "l.db"))
    pool = IntakePool(Collector(led, PriceTable.load()), workers=2, hmac_key=b"k")
    try:
        assert pool.offer([{"request": {}}, "not a copy"])["rejected"] == 1  # (not an object: here)
        end = time.monotonic() + 10
        while pool.stats()["rejected"] < 2 and time.monotonic() < end:  # (no request body: in its worker)
            time.sleep(0.05)
        assert pool.stats()["rejected"] == 2 and pool.stats()["held"] == 0
    finally:
        pool.close()


def test_a_body_sent_as_a_string_is_partitioned_and_judged_as_an_object_is(tmp_path):
    import json
    copies = _copies(4)
    for c in copies:  # as prefixwise-copy sends them
        c["request"], c["response"] = json.dumps(c["request"]), json.dumps(c["response"])
        c["request_headers"] = {}
    assert len({partition_key(c) for c in copies[0::4]}) == 1  # one conversation's turns (interleaved by 4)
    led = Ledger(str(tmp_path / "l.db"))
    pool = IntakePool(Collector(led, PriceTable.load()), workers=2, window=0.2, hmac_key=b"k")
    try:
        pool.offer(copies)
        s = _settle(pool, len(copies))
    finally:
        pool.close()
    assert s["judged"] == len(copies)


def _chat(c, system="You are a helpful assistant."):
    return {"provider": "openai", "start_time": T0 + c, "end_time": T0 + c + 1, "status": 200,
            "request": {"model": "gpt-5.6", "messages": [{"role": "system", "content": system},
                                                         {"role": "user", "content": f"conversation {c}"}]},
            "response": {"id": f"chatcmpl-{c}", "usage": {"prompt_tokens": 10, "completion_tokens": 1}}}


def test_conversations_that_share_a_system_prompt_are_spread_over_the_workers():
    """OpenAI chat: messages[0] is the system prompt every conversation shares; the conversation is its first
    message after it."""
    p = Partitioner(4)
    assert len({p.worker(_chat(c)) for c in range(50)}) == 4


def _responses(turn, previous=None):
    body = {"model": "gpt-5.6", "input": [{"role": "user", "content": f"turn {turn}"}]}
    if previous:
        body["previous_response_id"] = previous
    return {"provider": "openai", "start_time": T0 + turn, "end_time": T0 + turn + 1, "status": 200,
            "request": body, "response": {"id": f"resp_{turn}", "object": "response",
                                          "usage": {"input_tokens": 10, "output_tokens": 1}}}


def test_a_responses_turn_goes_to_the_worker_of_the_response_it_continues():
    """A Responses turn that continues one (previous_response_id) carries only its new items: it is routed to the
    worker that judged its parent, which can stitch it."""
    p = Partitioner(4)
    for start in range(8):  # several conversations, so a mistake would show
        first = _responses(start * 10)
        w = p.worker(first)
        prev = f"resp_{start * 10}"
        for t in range(1, 4):
            turn = _responses(start * 10 + t, previous=prev)
            assert p.worker(turn) == w
            prev = f"resp_{start * 10 + t}"


def test_a_worker_that_dies_is_replaced_and_what_it_held_is_counted_lost(tmp_path):
    led = Ledger(str(tmp_path / "l.db"))
    pool = IntakePool(Collector(led, PriceTable.load()), workers=2, window=30.0, hmac_key=b"k")
    try:
        copies = _copies(6)
        pool.offer(copies)
        end = time.monotonic() + 10
        while sum(s.get("received", 0) for s, _ in pool._worker) < len(copies) and time.monotonic() < end:
            time.sleep(0.05)
        held = pool._worker[0][0]["held"]
        assert held > 0
        os.kill(pool._procs[0].pid, signal.SIGKILL)
        end = time.monotonic() + 10
        while pool.stats()["restarts"] < 1 and time.monotonic() < end:
            time.sleep(0.05)
        s = pool.stats()
        assert s["restarts"] == 1 and s["lost"] == held
        assert pool._procs[0].is_alive()
        later = _copies(6)
        for c in later:
            c["start_time"] += 1000
            c["end_time"] += 1000
        pool.offer(later)  # the dead worker's conversations are judged again, by its replacement
    finally:
        pool.close(timeout=40)
    assert len(_rows(led)) == 2 * len(copies) - held


def test_close_ends_even_when_a_worker_died_with_its_inbox_full(tmp_path):
    led = Ledger(str(tmp_path / "l.db"))
    pool = IntakePool(Collector(led, PriceTable.load()), workers=2, window=60.0, hmac_key=b"k")
    os.kill(pool._procs[0].pid, signal.SIGKILL)
    pool._procs[0].join(5)
    for _ in range(50):  # fill what the dead worker's inbox can buffer
        pool.offer(_copies(20))
    start = time.monotonic()
    pool.close(timeout=2)
    assert time.monotonic() - start < 10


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
