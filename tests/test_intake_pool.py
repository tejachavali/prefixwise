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
    p = Partitioner(4)
    assert len({p.worker(c) for c in a}) == 1
    assert len({partition_key(c) for c in a}) == 1 and partition_key(a[0]) != partition_key(b[0])


def test_copies_that_name_no_session_all_go_to_one_worker():
    """Without a session named by the gateway, nothing cheap and sure says which conversation a copy is (a client
    that trims its history changes even its first message): they all go to one worker, which judges them as one
    process would."""
    p = Partitioner(4)
    copies = [c for n in range(20) for c in _conversation(n)]
    for c in copies:
        c["request_headers"] = {}
    assert {p.worker(c) for c in copies} == {0}


def test_sessions_named_are_spread_over_the_workers():
    p = Partitioner(4)
    assert len({p.worker(_conversation(n)[0]) for n in range(50)}) == 4


def test_the_partitioner_never_reads_a_body(monkeypatch):
    import prefixwise.intake_pool as pool_module
    monkeypatch.setattr(pool_module, "_json", lambda *a: (_ for _ in ()).throw(AssertionError("a body was read")),
                        raising=False)
    p = Partitioner(4)
    for c in _conversation(1):
        p.worker(c)
        c["request_headers"] = {}
        p.worker(c)


def _trimmed(c, turns=5):
    """One conversation whose client trims its history: from turn 3 the oldest messages are dropped, so its first
    message changes."""
    rng = random.Random(c)
    body = _body(rng, "anthropic", 2, 3, None)
    out, prompt = [], 20_000
    for i in range(turns):
        if i >= 3:
            body = dict(body, messages=body["messages"][2:])
        t = T0 + c * 0.001 + i * 10
        out.append({"provider": "anthropic", "start_time": t, "end_time": t + 1, "status": 200, "request": body,
                    "response": _response("anthropic", i, prompt, prompt - 400 if i else 0)})
        body, prompt = _append_turn(body), prompt + 400
    return out


def _one_and_many(tmp_path, copies, workers=3):
    one = Ledger(str(tmp_path / "one.db"))
    intake = Intake(Collector(one, PriceTable.load()), window=0.2, hmac_key=b"k")
    intake.offer(copies)
    _settle(intake, len(copies))
    intake.close()
    many = Ledger(str(tmp_path / "many.db"))
    pool = IntakePool(Collector(many, PriceTable.load()), workers=workers, window=0.2, hmac_key=b"k")
    try:
        pool.offer(copies)
        _settle(pool, len(copies))
    finally:
        pool.close()
    return _rows(one), _rows(many)


def test_a_conversation_whose_history_is_trimmed_gets_the_rows_one_process_gives(tmp_path):
    copies = [c for turn in zip(*[_trimmed(n) for n in range(6)]) for c in turn]
    one, many = _one_and_many(tmp_path, copies)
    assert many == one and len(many) == len(copies)


def test_a_session_named_on_some_turns_only_gets_the_rows_one_process_gives(tmp_path):
    convs = [_conversation(n) for n in range(6)]
    for conv in convs:
        for i, c in enumerate(conv):
            if i % 2:
                c["request_headers"] = {}
    copies = [c for turn in zip(*convs) for c in turn]
    one, many = _one_and_many(tmp_path, copies)
    assert many == one and len(many) == len(copies)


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


def test_a_body_sent_as_a_string_is_judged_as_an_object_is(tmp_path):
    import json
    copies = _copies(4)
    for c in copies:  # as prefixwise-copy sends them
        c["request"], c["response"] = json.dumps(c["request"]), json.dumps(c["response"])
    led = Ledger(str(tmp_path / "l.db"))
    pool = IntakePool(Collector(led, PriceTable.load()), workers=2, window=0.2, hmac_key=b"k")
    try:
        pool.offer(copies)
        s = _settle(pool, len(copies))
    finally:
        pool.close()
    assert s["judged"] == len(copies)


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


def test_a_worker_that_fails_as_it_starts_is_retried_with_backoff_and_reported(tmp_path):
    """A worker that cannot start (here, made to fail at once) is not restarted every quarter of a second: the
    waits double, up to 30 s. /health shows it, with its last error; after 3 failures in a row the intake is
    degraded. Its copies are dropped and counted, never handed to a worker that is down; the others go on."""
    led = Ledger(str(tmp_path / "l.db"))
    pool = IntakePool(Collector(led, PriceTable.load()), workers=2, window=0.2, hmac_key=b"k",
                      _fail_at_start={0})
    try:
        time.sleep(4.0)
        s = pool.stats()
        w0, w1 = s["workers"]
        assert 2 <= w0["restarts"] <= 5, w0  # 0.25, 0.5, 1, 2 s apart: not 16 times in 4 s
        assert w0["state"] in ("restarting", "starting") and w0["last_error"] == "RuntimeError"
        assert w1["state"] == "running" and w1["restarts"] == 0
        assert s["degraded"] is True
        copies = _copies(8)
        out = pool.offer(copies)
        mine = [c for c in copies if Partitioner(2).worker(c) == 1]
        assert out["queued"] == len(mine) and out["dropped"] == len(copies) - len(mine)
        _settle(pool, len(copies))
        assert pool.stats()["lost"] == 0
    finally:
        pool.close()
    assert len(_rows(led)) == len(mine)


def test_a_healthy_pool_is_not_degraded(tmp_path):
    pool = IntakePool(Collector(Ledger(str(tmp_path / "l.db")), PriceTable.load()), workers=2, hmac_key=b"k")
    try:
        time.sleep(1.0)
        s = pool.stats()
        assert s["degraded"] is False and [w["state"] for w in s["workers"]] == ["running", "running"]
    finally:
        pool.close()


def _keep_offering(pool, seconds):
    """Copies of new conversations without a session (all to worker 0), every 0.1 s, for `seconds`."""
    end, n = time.monotonic() + seconds, 0
    while time.monotonic() < end:
        batch = _conversation(1000 + n)[:1]
        batch[0]["request_headers"] = {}
        pool.offer(batch)
        n += 1
        time.sleep(0.1)
    return n


def test_a_worker_that_dies_soon_after_it_starts_working_backs_off_and_shows_degraded(tmp_path):
    """Adversarial: the worker starts, reports, and dies 0.7 s later, again and again. One report is not proof it
    works: the streak ends only after it stays up STABLE_SECONDS. So its waits grow, the intake shows degraded,
    and once it has failed twice in a row its copies are dropped and counted, not handed to it and lost."""
    led = Ledger(str(tmp_path / "l.db"))
    pool = IntakePool(Collector(led, PriceTable.load()), workers=2, window=0.2, hmac_key=b"k",
                      _die_after={0: 0.7})
    try:
        sent = _keep_offering(pool, 12.0)
        s = pool.stats()
        w0 = s["workers"][0]
        assert w0["failures_in_a_row"] >= 3 and s["degraded"] is True, w0
        assert w0["restarts"] <= 7, w0  # (0.25, 0.5, 1, 2, 4 s ...: not 14 times)
        assert s["lost"] <= 30, s  # at most what it took before its second failure in a row
        assert s["dropped"] >= sent - 60, s
    finally:
        pool.close(timeout=5)


@pytest.mark.parametrize("field,bad", [("status", float("nan")), ("status", float("inf")), ("status", 10 ** 400),
                                       ("start_time", float("nan")), ("end_time", float("inf")),
                                       ("start_time", 10 ** 400)])
def test_a_copy_whose_numbers_are_not_numbers_is_refused_alone(tmp_path, field, bad):
    """Python's json reads NaN, Infinity and integers of any size: such a copy is refused, counted, and kills
    nothing."""
    copies = _copies(2)
    led = Ledger(str(tmp_path / "l.db"))
    pool = IntakePool(Collector(led, PriceTable.load()), workers=2, window=0.2, hmac_key=b"k")
    try:
        pool.offer([dict(copies[0], **{field: bad})] + copies)
        end = time.monotonic() + 15
        while time.monotonic() < end and (pool.stats()["held"] or pool.stats()["rejected"] < 1):
            time.sleep(0.05)
        s = pool.stats()
        assert s["rejected"] == 1 and s["lost"] == 0 and s["restarts"] == 0, s
        assert all(w["state"] == "running" for w in s["workers"])
    finally:
        pool.close()
    assert len(_rows(led)) == len(copies)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 10 ** 400])
def test_the_one_process_intake_refuses_such_a_copy_and_answers(tmp_path, bad):
    copies = _copies(2)
    led = Ledger(str(tmp_path / "l.db"))
    intake = Intake(Collector(led, PriceTable.load()), window=0.2, hmac_key=b"k")
    try:
        out = intake.offer([dict(copies[0], status=bad)] + copies)
        assert out["rejected"] == 1 and out["queued"] == len(copies)
        _settle(intake, len(copies))
    finally:
        intake.close()
    assert len(_rows(led)) == len(copies)


def test_health_shows_the_kind_of_error_not_its_text(tmp_path):
    """/health is not behind the token: an exception's message can name paths or settings. It shows the
    exception's class; stderr has the whole message."""
    pool = IntakePool(Collector(Ledger(str(tmp_path / "l.db")), PriceTable.load()), workers=2, hmac_key=b"k",
                      _fail_at_start={0})
    try:
        time.sleep(1.5)
        assert pool.stats()["workers"][0]["last_error"] == "RuntimeError"
    finally:
        pool.close()


def test_the_latest_error_is_reported_not_the_first(tmp_path):
    pool = IntakePool(Collector(Ledger(str(tmp_path / "l.db")), PriceTable.load()), workers=2, hmac_key=b"k",
                      _fail_at_start={0})
    try:
        time.sleep(1.5)
        assert pool.stats()["workers"][0]["last_error"] == "RuntimeError"
        pool._options["fail_at_start"] = set()  # (it starts the next time; then it is killed)
        end = time.monotonic() + 15
        while pool.stats()["workers"][0]["state"] != "running" and time.monotonic() < end:
            time.sleep(0.05)
        os.kill(pool._procs[0].pid, signal.SIGKILL)
        end = time.monotonic() + 5
        while pool.stats()["workers"][0]["last_error"] == "RuntimeError" and time.monotonic() < end:
            time.sleep(0.05)
        assert pool.stats()["workers"][0]["last_error"] == "exit code -9"
    finally:
        pool.close()


def test_a_dead_workers_last_stats_do_not_count_for_the_next_one(tmp_path):
    """Stats still in the outbox from a worker that died must not overwrite its replacement's (each start has its
    own number)."""
    pool = IntakePool(Collector(Ledger(str(tmp_path / "l.db")), PriceTable.load()), workers=2, hmac_key=b"k")
    try:
        time.sleep(1.0)
        gen = pool._gen[0]
        pool._outbox.put(("stats", 0, gen - 1, {"received": 999, "judged": 999}, {}))  # (from an earlier start)
        time.sleep(0.5)
        assert pool._worker[0][0].get("received", 0) != 999
    finally:
        pool.close()


def test_close_does_not_wait_for_a_goodbye_from_a_dead_worker(tmp_path):
    pool = IntakePool(Collector(Ledger(str(tmp_path / "l.db")), PriceTable.load()), workers=2, hmac_key=b"k")
    time.sleep(1.0)
    os.kill(pool._procs[0].pid, signal.SIGKILL)
    pool._procs[0].join(5)
    start = time.monotonic()
    pool.close(timeout=5)
    assert time.monotonic() - start < 4
