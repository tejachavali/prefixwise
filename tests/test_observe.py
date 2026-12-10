"""POST /api/v1/observe, the observer behind it: live gateway events give the import's verdicts.

The traffic of tests/test_gateway_import.py, posted as live events (in order, shuffled, in end order,
from many threads at once), must come out of the ledger exactly as importing it as a log does: same
causes, details, avoidable tokens and cost, same times. Also on a proxy that fixes requests and runs
an engine, since an observed event is not sent by it. Plus: a repeat is recorded once, bad events are
refused with a reason and nothing else is affected, a batch with some good events is accepted, an
event dated far ahead is refused, a stream's final usage object is a response, and a full queue
refuses (by count and by bytes)."""

import json
import random
import threading
import time

import pytest

from prefixwise.gateway_import import EntryError, parse_entry, read_log, replay, request_key
from prefixwise.ledger import Ledger
from prefixwise.observe import Observer
from prefixwise.proxy import PrefixwiseProxy
from test_gateway_import import T0, _append_turn, _body, _response, _traffic

def _rows(path):
    """Every column of every row, in turn order, except the autoincrement id and the request id (a
    random UUID per request): a row that differs in any other column is a difference, not only in the
    eight the import's tests compare."""
    with Ledger(path).reader() as conn:
        cur = conn.execute("SELECT * FROM entries ORDER BY recorded_at, id")
        keep = [i for i, col in enumerate(d[0] for d in cur.description) if col not in ("id", "request_id")]
        return [tuple(r[i] for i in keep) for r in cur]


def _verdicts(path):
    """The verdict columns only, by name: cause, detail, tokens, cost, time."""
    with Ledger(path).reader() as conn:
        return [tuple(r) for r in conn.execute(
            "SELECT session_id, cause, detail, prompt_tokens, cached_tokens, avoidable_tokens, "
            "ROUND(COALESCE(avoidable_cost, -1), 9), recorded_at FROM entries ORDER BY recorded_at, id")]


HOLD = 0.3  # seconds; long enough for a test's posts to arrive together, short enough to be quick


def _event(e):
    return {"start_time": e["start"], "end_time": e["end"], "request": e["body"], "response": e["response"],
            "request_headers": e["headers"]}


def _proxy(path, **settings):
    kw = dict(engine="", kv_events="", fixes=(), otel="", collector_url="")
    kw.update(settings)
    return PrefixwiseProxy(ledger_path=path, mock=False, upstream_url="http://observe.invalid", **kw)


def _imported(traffic, tmp_path, engine=None):
    log = tmp_path / "gateway.jsonl"
    log.write_text("\n".join(json.dumps(_event(e)) for e in traffic) + "\n")
    replay(read_log(log)[0], str(tmp_path / "import.db"), engine=engine)
    return _rows(str(tmp_path / "import.db"))


def _observed(posts, path, hold=HOLD, threads=1, proxy=None):
    """Post each payload to an observer (from `threads` threads at once), wait, close."""
    proxy = proxy or _proxy(path)
    obs = Observer(proxy, hold=hold)
    replies = []
    if threads == 1:
        replies = [obs.post(p) for p in posts]
    else:
        lock, barrier = threading.Lock(), threading.Barrier(threads)

        def run(chunk):
            barrier.wait()
            for p in chunk:
                r = obs.post(p)
                with lock:
                    replies.append(r)
        ts = [threading.Thread(target=run, args=(posts[i::threads],)) for i in range(threads)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    assert obs.flush(10)
    stats = obs.snapshot()
    obs.close()
    proxy.close()
    return replies, stats


def test_posted_traffic_gives_the_imported_verdicts(tmp_path):
    for seed in range(20):
        traffic = _traffic(seed)
        d = tmp_path / str(seed)
        d.mkdir()
        replies, stats = _observed([_event(e) for e in traffic], str(d / "observe.db"), hold=0)
        assert all(code == 202 for code, _ in replies)
        assert stats["recorded"] == len(traffic) and stats["failed"] == 0
        assert _rows(str(d / "observe.db")) == _imported(traffic, d), seed


def test_a_batch_gives_the_imported_verdicts(tmp_path):
    traffic = _traffic(7)
    replies, _ = _observed([{"events": [_event(e) for e in traffic]}], str(tmp_path / "o.db"), hold=0)
    assert replies == [(202, {"accepted": len(traffic)})]
    assert _rows(str(tmp_path / "o.db")) == _imported(traffic, tmp_path)


def _overlap(seconds):
    """Session a's request runs `seconds`; session b's, with the same tools and system prompt, starts
    half a second later, takes 2 s, and reads nothing. Then a second turn of each."""
    rng = random.Random(9)
    a, b = _body(rng, "openai", 3, 2, None), _body(rng, "openai", 3, 2, None)
    b["tools"], b["messages"][0] = a["tools"], a["messages"][0]
    b["messages"][1:] = [{"role": "user", "content": "Another question entirely."}]
    calls = [("a", a, 0, seconds), ("b", b, 0.5, 2.5), ("b", _append_turn(b), 3, 4),
             ("a", _append_turn(a), seconds + 5, seconds + 6)]
    return [{"start": T0 + t0, "end": T0 + t1, "body": body, "headers": {"x-session-id": s},
             "response": _response("openai", i, 20_000, 0)} for i, (s, body, t0, t1) in enumerate(calls)]


def test_posts_in_end_order_give_the_imported_verdicts(tmp_path):
    """A plugin posts each request when it ends: here the first to start is posted after two others."""
    traffic = _overlap(8)
    by_end = sorted(traffic, key=lambda e: e["end"])
    assert by_end != traffic  # the case is real
    _, stats = _observed([_event(e) for e in by_end], str(tmp_path / "o.db"))  # all within the hold
    assert stats["late"] == 0
    assert _rows(str(tmp_path / "o.db")) == _imported(traffic, tmp_path)
    assert "sent_before_cache_written" in [r[2] for r in _verdicts(str(tmp_path / "o.db"))]


def test_a_request_longer_than_the_hold_the_documented_difference(tmp_path):
    """Posted in end order, a 60 s request comes after a shorter one was recorded. The import sees that
    the short one was sent before the long one's cache entry existed; the observer cannot. Turns sent
    one after another keep their verdicts, and the long request is recorded and counted late."""
    traffic = _overlap(60)
    _imported(traffic, tmp_path)
    proxy = _proxy(str(tmp_path / "o.db"))
    obs = Observer(proxy, hold=0)
    for e in sorted(traffic, key=lambda e: e["end"]):
        assert obs.post(_event(e))[0] == 202
        assert obs.flush(5)  # the hold is over before the next one ends
    assert obs.snapshot()["late"] == 1 and obs.snapshot()["recorded"] == 4
    obs.close()
    proxy.close()
    observed, imported = (_verdicts(str(tmp_path / n)) for n in ("o.db", "import.db"))
    differ = [(o[0], o[2], i[2]) for o, i in zip(observed, imported) if o != i]
    assert differ == [("b", None, "sent_before_cache_written")]


ALL_FIXES = ("canonical_tools", "auto_breakpoints", "cache_key")


@pytest.mark.parametrize("engine", ["", "vllm", "sglang"])
def test_the_same_rows_on_a_proxy_that_fixes_requests_and_runs_an_engine(tmp_path, engine):
    """The serving proxy's fixes and injections apply to what it sends, never to an observed event."""
    for seed in range(10):
        traffic = _traffic(seed, n_turns=10)
        d = tmp_path / str(seed)
        d.mkdir()
        proxy = _proxy(str(d / "o.db"), engine=engine, fixes=ALL_FIXES)
        _observed([_event(e) for e in traffic], str(d / "o.db"), hold=0, proxy=proxy)
        assert _rows(str(d / "o.db")) == _imported(traffic, d, engine=engine or None), seed


def test_reordered_tools_are_named_on_a_proxy_that_would_fix_them(tmp_path):
    """The review's example: with canonical_tools on, observe said routing_miss, 0 avoidable, and
    recorded the fix as applied to a request Prefixwise never sent."""
    body = _body(random.Random(10), "openai", 3, 2, None)
    nxt = _append_turn(body)
    nxt["tools"] = list(reversed(nxt["tools"]))
    traffic = [{"start": T0 + 60 * i, "end": T0 + 60 * i + 1, "body": b, "headers": {"x-session-id": "s"},
                "response": _response("openai", i, 20_000 + 400 * i, 0)} for i, b in enumerate((body, nxt))]
    _observed([_event(e) for e in traffic], str(tmp_path / "o.db"), hold=0,
              proxy=_proxy(str(tmp_path / "o.db"), fixes=ALL_FIXES))
    first, second = _verdicts(str(tmp_path / "o.db"))
    assert second[1] == "tool_reserialize" and second[5] > 0
    assert _rows(str(tmp_path / "o.db")) == _imported(traffic, tmp_path)


class _Engine:
    """KV events of a live engine: an observed event must take no token from it."""
    block_size = 16

    def __getattr__(self, name):
        raise AssertionError(f"an observed event used the engine's events: {name}")


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_an_observed_request_is_left_as_it_was_sent(engine):
    proxy = _proxy(":memory:", engine=engine, fixes=ALL_FIXES)
    proxy.engine_events = _Engine()
    body = _body(random.Random(1), "openai", 3, 2, None)
    ctx = proxy.prepare("openai", body, {"x-session-id": "s"}, at=T0, observed=True)
    assert ctx["forward_body"] == body
    assert ctx["engine_token"] is None and not ctx["injected"] and not ctx["fixes_applied"]
    proxy.engine_events = None
    proxy.close()


def test_an_observed_request_waits_for_no_live_recording(monkeypatch):
    """One worker records every event: a wait for a live stream being recorded would stall them all."""
    def refuse(self, timeout=None):
        raise AssertionError("waited")
    proxy = _proxy(":memory:")
    body = {"model": "claude-sonnet-4-6", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}
    live = proxy.prepare("anthropic", body, {"x-session-id": "s"})
    ev = proxy.begin_recording(live)
    proxy._announced["msg_1"] = ev
    thread = {**body, "thread": {"type": "continue", "previous_message_id": "msg_1"}}
    with monkeypatch.context() as m:
        m.setattr(type(ev), "wait", refuse)
        for b in (body, thread):
            proxy.prepare("anthropic", b, {"x-session-id": "s"}, at=T0, observed=True)
            with pytest.raises(AssertionError, match="waited"):  # a live one does wait
                proxy.prepare("anthropic", b, {"x-session-id": "s"})
    proxy.close()


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_the_import_keeps_the_engine_it_was_given(tmp_path, engine):
    """import gateway --engine shares the observed mode: the prompt layout must still be the engine's."""
    proxy = _proxy(":memory:", engine=engine)
    ctx = proxy.prepare("openai", _body(random.Random(1), "openai", 2, 1, None), {}, at=T0, observed=True)
    assert proxy._record(ctx, 200, []).engine == engine
    proxy.close()


def test_out_of_order_and_concurrent_posts_are_recorded_in_turn_order(tmp_path):
    """Shuffled, and from eight threads at once: within the hold, the events are put back in time
    order, so every turn is compared with the turn before it, as in the import."""
    for seed in range(10):
        traffic = _traffic(seed, n_turns=12)
        d = tmp_path / str(seed)
        d.mkdir()
        posts = [_event(e) for e in traffic]
        random.Random(seed).shuffle(posts)
        _, stats = _observed(posts, str(d / "observe.db"), threads=8)
        assert stats["recorded"] == len(traffic) and stats["late"] == 0
        assert _rows(str(d / "observe.db")) == _imported(traffic, d), seed


def test_an_event_later_than_the_hold_is_still_recorded_and_counted_late(tmp_path):
    traffic = _traffic(1, n_turns=4)
    proxy = _proxy(str(tmp_path / "o.db"))
    obs = Observer(proxy, hold=0)
    for e in traffic[1:]:
        assert obs.post(_event(e))[0] == 202
    assert obs.flush(5)
    assert obs.post(_event(traffic[0]))[0] == 202  # the first turn, after the others were recorded
    assert obs.flush(5)
    assert obs.snapshot()["late"] == 1 and obs.snapshot()["recorded"] == len(traffic)
    obs.close()
    proxy.close()


def test_overlapping_requests_overlap_as_in_the_import(tmp_path):
    """The import's overlap case, live: the long request was in flight while the short one ran."""
    rng = random.Random(3)
    body = _body(rng, "openai", 3, 2, None)
    nxt = _append_turn(body)
    events = [{"timestamp": T0 + 5, "duration_ms": 1000, "request": nxt, "headers": {"x-session-id": "c"},
               "response": _response("openai", 2, 20_400, 0)},
              {"timestamp": T0, "duration_ms": 8000, "request": body, "headers": {"x-session-id": "c"},
               "response": _response("openai", 1, 20_000, 0)}]
    _observed(events, str(tmp_path / "o.db"))
    assert [r[1] for r in _verdicts(str(tmp_path / "o.db"))] == ["first_write", "unknown"]


def test_a_malformed_event_is_refused_with_its_reason_and_nothing_else_is_affected(tmp_path):
    traffic = _traffic(5)
    good = [_event(e) for e in traffic]
    bad = [{"request": good[0]["request"], "response": good[0]["response"]},  # no start time
           {"start_time": T0, "request": "not json", "response": {}},
           "not an object"]
    batch = good[:3] + bad[:1] + good[3:] + bad[1:]
    replies, stats = _observed([{"events": batch}], str(tmp_path / "o.db"), hold=0)
    (code, reply), = replies
    assert code == 202 and reply["accepted"] == len(good)  # some good events: queued, the bad listed
    assert [r["index"] for r in reply["rejected"]] == [3, len(batch) - 2, len(batch) - 1]
    assert "start time" in reply["rejected"][0]["reason"]
    assert "request body" in reply["rejected"][1]["reason"]
    assert "JSON object" in reply["rejected"][2]["reason"]
    assert reply["error"]["message"]
    assert stats["rejected"] == 3 and stats["recorded"] == len(good)
    assert _rows(str(tmp_path / "o.db")) == _imported(traffic, tmp_path)  # as if the bad ones never came


def test_a_repeat_is_counted_and_recorded_once(tmp_path):
    """A plugin that retries a post whose 202 it missed: the same request again."""
    traffic = _traffic(2, n_turns=4)
    posts = [_event(e) for e in traffic] + [_event(traffic[1])]
    replies, stats = _observed(posts, str(tmp_path / "o.db"), hold=0)
    assert replies[-1] == (202, {"accepted": 0, "repeated": 1})
    assert stats["repeated"] == 1 and stats["recorded"] == len(traffic)
    assert _rows(str(tmp_path / "o.db")) == _imported(traffic, tmp_path)


def _without_usage(ev):
    return {**ev, "response": {k: v for k, v in ev["response"].items() if k != "usage"}}


@pytest.mark.parametrize("one_post", [True, False])
@pytest.mark.parametrize("usage_first", [True, False])
def test_of_two_copies_waiting_the_one_with_usage_is_recorded(tmp_path, one_post, usage_first):
    """The import's rule for a request logged twice."""
    traffic = _traffic(2, n_turns=4)
    posts = [_event(e) for e in traffic]
    pair = [posts[1], _without_usage(posts[1])]
    posts[1:2] = pair if usage_first else pair[::-1]
    _, stats = _observed([{"events": posts}] if one_post else posts, str(tmp_path / "o.db"))
    assert stats["repeated"] == 1 and stats["recorded"] == 4 and stats["pending_bytes"] == 0
    assert _rows(str(tmp_path / "o.db")) == _imported(traffic, tmp_path)


def test_a_refused_post_can_be_retried():
    """A 503 queued nothing, so the retry is not a repeat."""
    traffic = _traffic(2, n_turns=2)
    obs = Observer(_proxy(":memory:"), hold=0, max_pending=1)
    assert obs.post({"events": [_event(e) for e in traffic]})[0] == 503
    assert obs.post(_event(traffic[0])) == (202, {"accepted": 1})
    obs.close()


def test_closing_says_how_many_events_were_not_recorded(monkeypatch, capsys):
    from prefixwise import observe
    entered, release = threading.Event(), threading.Event()

    def stuck(*_a):
        entered.set()
        release.wait(10)
        return "recorded"
    monkeypatch.setattr(observe, "apply_step", stuck)
    obs = Observer(_proxy(":memory:"), hold=0)
    obs.post({"events": [_event(e) for e in _traffic(2, n_turns=3)]})
    assert entered.wait(5)
    assert obs.close(0.05) == 3
    assert "3 observed event(s) were not recorded" in capsys.readouterr().err
    release.set()
    obs._worker.join(5)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_times_that_are_not_finite_are_refused(bad):
    ev = {**_event(_traffic(0, n_turns=1)[0]), "start_time": bad}
    obs = Observer(_proxy(":memory:"), hold=0)
    assert obs.post(ev)[0] == 400 and obs.snapshot()["accepted"] == 0
    obs.close()


def test_an_event_dated_far_ahead_of_this_clock_is_refused():
    ev = _event(_traffic(0, n_turns=1)[0])
    later = time.time() + 3600
    ev["start_time"], ev["end_time"] = later, later + 1
    obs = Observer(_proxy(":memory:"), hold=0)
    code, reply = obs.post(ev)
    assert code == 400 and "clock" in reply["rejected"][0]["reason"]
    assert obs.snapshot()["accepted"] == 0
    obs.close()


def test_the_queue_is_bounded_in_bytes_as_well_as_events():
    traffic = _traffic(2, n_turns=3)
    obs = Observer(_proxy(":memory:"), hold=60, max_pending_bytes=10)
    code, reply = obs.post(_event(traffic[0]))
    assert code == 503 and "bytes" in reply["error"]["message"]
    assert obs.snapshot()["refused"] == 1 and obs.snapshot()["pending"] == 0
    assert obs.close(5) == 0


def test_a_bad_envelope_is_refused():
    obs = Observer(_proxy(":memory:"), hold=0)
    assert obs.post({"events": "x"})[0] == 400
    assert obs.post({"events": []})[0] == 400
    assert obs.post({"events": [{}] * 1001})[0] == 400
    assert obs.snapshot()["accepted"] == 0
    obs.close()


def test_a_stream_reported_by_its_final_usage_object_alone(tmp_path):
    """A streamed call has no response body to log: the gateway posts the final usage on its own."""
    traffic = _traffic(11)
    streamed = []
    for e in traffic:
        ev = _event(e)
        ev["request"] = {**ev["request"], "stream": True}
        ev["response"] = e["response"]["usage"]  # only the usage object
        streamed.append(ev)
    replies, stats = _observed(streamed, str(tmp_path / "o.db"), hold=0)
    assert all(code == 202 for code, _ in replies) and stats["recorded"] == len(traffic)
    _imported(traffic, tmp_path)  # writes import.db
    observed, imported = _verdicts(str(tmp_path / "o.db")), _verdicts(str(tmp_path / "import.db"))
    assert observed == imported  # same verdicts, tokens, cost and times
    assert all(r[3] > 0 for r in observed)  # the usage was read, not taken as empty


def test_a_full_queue_refuses_and_queues_nothing():
    traffic = _traffic(2, n_turns=3)
    proxy = _proxy(":memory:")
    obs = Observer(proxy, hold=60, max_pending=2)  # held: nothing is recorded during the test
    assert obs.post({"events": [_event(e) for e in traffic[:2]]})[0] == 202
    code, reply = obs.post(_event(traffic[2]))
    assert code == 503 and "retry" in reply["error"]["message"]
    assert obs.snapshot()["pending"] == 2 and obs.snapshot()["refused"] == 1
    obs.close(5)  # closing records what is held at once
    assert obs.snapshot()["recorded"] == 2 and obs.snapshot()["pending"] == 0
    assert obs.post(_event(traffic[2]))[0] == 503  # closed
    assert obs.snapshot()["refused"] == 2
    proxy.close()


def test_the_proxy_records_what_is_waiting_when_it_closes(tmp_path):
    traffic = _traffic(4, n_turns=3)
    proxy = _proxy(str(tmp_path / "o.db"))
    proxy.observer.hold = 60
    assert proxy.observer.post({"events": [_event(e) for e in traffic]})[0] == 202
    proxy.close()
    assert len(_rows(str(tmp_path / "o.db"))) == len(traffic)


# -- over HTTP: POST /api/v1/observe ----------------------------------------------------------

def _serve(proxy):
    from prefixwise.proxy import PrefixwiseHTTPServer, make_handler
    srv = PrefixwiseHTTPServer(("127.0.0.1", 0), make_handler(proxy))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _post(url, payload, headers=None, raw=None):
    import urllib.error
    import urllib.request
    data = raw if raw is not None else json.dumps(payload).encode()
    req = urllib.request.Request(url + "/api/v1/observe", data=data, method="POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_posting_over_http_gives_the_imported_verdicts(tmp_path):
    traffic = _traffic(3, n_turns=10)
    proxy = _proxy(str(tmp_path / "o.db"))
    proxy.observer.hold = HOLD
    srv, url = _serve(proxy)
    try:
        posts = [_event(e) for e in traffic]
        random.Random(3).shuffle(posts)
        for p in posts:
            assert _post(url, p) == (202, {"accepted": 1})
        assert proxy.observer.flush(10)
        import urllib.request
        with urllib.request.urlopen(url + "/health", timeout=5) as r:
            health = json.loads(r.read())
        assert health["observe"]["recorded"] == len(traffic) and health["observe"]["pending"] == 0
    finally:
        srv.shutdown()
        proxy.close()
    assert _rows(str(tmp_path / "o.db")) == _imported(traffic, tmp_path)


def test_the_token_is_checked_when_set():
    import urllib.error
    import urllib.request
    ev = _event(_traffic(0, n_turns=1)[0])
    proxy = _proxy(":memory:")
    proxy.observer.hold = 0
    srv, url = _serve(proxy)
    try:
        assert _post(url, ev)[0] == 202  # no token set: open, like the rest of the API
        proxy.observe_token = "gateway-secret"
        assert _post(url, ev)[0] == 401
        assert _post(url, ev, {"Authorization": "Bearer wrong"})[0] == 401
        assert _post(url, ev, {"Authorization": "Bearer gateway-secret"})[0] == 202
        assert _post(url, ev, {"X-Prefixwise-Token": "gateway-secret"})[0] == 202
        proxy.auth_token = "admin-secret"  # the proxy's own token is accepted here too
        assert _post(url, ev, {"Authorization": "Bearer admin-secret"})[0] == 202
        assert _post(url, ev, {"Authorization": "Bearer gateway-secret"})[0] == 202
        assert _post(url, ev)[0] == 401
        # the observe token opens only /observe, not the rest of the API
        req = urllib.request.Request(url + "/api/v1/summary", headers={"X-Prefixwise-Token": "gateway-secret"})
        try:
            urllib.request.urlopen(req, timeout=5)
            raise AssertionError("the observe token opened /api/v1/summary")
        except urllib.error.HTTPError as e:
            assert e.code == 401
        # every post was the same event: recorded once, the other posts counted as repeats
        assert proxy.observer.flush(5) and proxy.observer.snapshot()["recorded"] == 1
        assert proxy.observer.snapshot()["repeated"] == 4
    finally:
        srv.shutdown()
        proxy.close()


def test_malformed_and_oversized_bodies_are_refused_with_a_reason(monkeypatch):
    from prefixwise import proxy as proxy_mod
    proxy = _proxy(":memory:")
    proxy.observer.hold = 0
    srv, url = _serve(proxy)
    try:
        code, reply = _post(url, None, raw=b"{not json")
        assert code == 400 and "invalid JSON" in reply["error"]["message"]
        code, reply = _post(url, [1, 2])
        assert code == 400 and "object" in reply["error"]["message"]
        code, reply = _post(url, {"events": [{"request": {}, "response": {}}]})
        assert code == 400 and "start time" in reply["rejected"][0]["reason"]
        monkeypatch.setattr(proxy_mod, "OBSERVE_MAX_BYTES", 100)
        code, reply = _post(url, _event(_traffic(0, n_turns=1)[0]))
        assert code == 413 and "100 bytes" in reply["error"]["message"]
        assert proxy.observer.snapshot()["accepted"] == 0
    finally:
        srv.shutdown()
        proxy.close()


def test_an_edge_observes_and_its_collector_records(tmp_path):
    """An edge (prefixwise serve --collector) serves /observe too: its records go to the collector."""
    traffic = _traffic(6, n_turns=6)
    coll = PrefixwiseProxy(ledger_path=str(tmp_path / "c.db"), mock=True, collector_url="")
    coll.collect_only = True
    csrv, curl = _serve(coll)
    edge = PrefixwiseProxy(mock=True, collector_url=curl, engine="", kv_events="", fixes=(), otel="")
    edge.observer.hold = 0
    esrv, eurl = _serve(edge)
    try:
        assert _post(eurl, {"events": [_event(e) for e in traffic]})[0] == 202
        assert edge.observer.flush(10)
        edge.close()  # sends what the edge still holds
        _imported(traffic, tmp_path)  # writes import.db
        # The same verdicts; the collector stamps a row when the record arrives (recorded_at).
        assert [r[:-1] for r in _verdicts(str(tmp_path / "c.db"))] == \
            [r[:-1] for r in _verdicts(str(tmp_path / "import.db"))]
    finally:
        esrv.shutdown()
        csrv.shutdown()
        coll.close()


# -- the parser and the key the import and the observer share ------------------------------------

RAW = {"start_time": T0, "request": {"model": "gpt-5", "messages": []}, "response": {"id": "r", "usage": {}}}


@pytest.mark.parametrize("raw, reason", [
    (None, "JSON object"), ([], "JSON object"), ("x", "JSON object"),
    ({k: v for k, v in RAW.items() if k != "request"}, "no request body"),
    ({**RAW, "request": "{not json"}, "no request body"),
    ({k: v for k, v in RAW.items() if k != "response"}, "no response"),
    ({**RAW, "response": [1]}, "no response"),
    ({k: v for k, v in RAW.items() if k != "start_time"}, "no start time"),
    ({**RAW, "start_time": "yesterday"}, "no start time"),
    ({**RAW, "start_time": True}, "no start time")])
def test_an_event_that_cannot_be_used_says_why(raw, reason):
    with pytest.raises(EntryError, match=reason):
        parse_entry(raw)


@pytest.mark.parametrize("fields, end, first, timed", [
    ({}, 0, 0, False),
    ({"end_time": T0 + 9}, 9, 9, True),
    ({"latency_ms": 1500}, 1.5, 1.5, True),
    ({"duration": 2}, 2, 2, True),
    ({"latency_ms": True}, 0, 0, True),  # not a number
    ({"end_time": T0 - 5}, 0, 0, True),  # never before its start
    ({"end_time": T0 + 9, "ttft_ms": 500}, 9, 0.5, True),
    ({"end_time": T0 + 9, "first_token_time": T0 + 1}, 9, 1, True),
    ({"end_time": T0 + 9, "first_token_time": T0 + 99}, 9, 9, True),  # kept inside the request
    ({"end_time": T0 + 9, "first_token_time": T0 - 99}, 9, 0, True)])
def test_an_events_times(fields, end, first, timed):
    e = parse_entry({**RAW, **fields}, "here")
    assert (e["end"] - T0, e["first"] - T0, e["timed"], e["line"]) == (end, first, timed, "here")


def test_an_events_bodies_headers_and_lone_usage():
    usage = {"prompt_tokens": 5}
    e = parse_entry({**RAW, "request": json.dumps(RAW["request"]), "response": json.dumps(usage),
                     "headers": {"X-Session-Id": 7}, "status": "error"})
    assert e["body"] == RAW["request"] and e["response"] == {"usage": usage}
    assert e["headers"] == {"x-session-id": "7"} and e["status"] == 500
    assert parse_entry({**RAW, "headers": "x"})["headers"] == {}


def test_a_request_key_needs_the_id_the_start_and_the_body():
    key = request_key(parse_entry(RAW))
    assert key == request_key(parse_entry({**RAW, "end_time": T0 + 5, "response": {"id": "r"}}))
    for other in ({"response": {"id": "r2"}}, {"start_time": T0 + 1}, {"request": {"model": "gpt-5"}}):
        assert request_key(parse_entry({**RAW, **other})) != key
    for no_id in ({}, {"id": ""}, {"id": 5}):
        assert request_key(parse_entry({**RAW, "response": no_id})) is None


def test_a_different_request_with_the_same_response_id_is_not_a_repeat():
    """A gateway's response cache answers later requests with the stored id."""
    obs = Observer(_proxy(":memory:"), hold=60)
    assert obs.post({"events": [RAW, {**RAW, "start_time": T0 + 5}]}) == (202, {"accepted": 2})
    no_id = {**RAW, "response": {"usage": {"prompt_tokens": 5}}}
    assert obs.post({"events": [no_id, no_id]}) == (202, {"accepted": 2})  # cannot be told apart: both kept
    obs.close()


def test_the_recent_keys_are_bounded(monkeypatch):
    from prefixwise import observe
    monkeypatch.setattr(observe, "RECENT_KEYS", 2)
    obs = Observer(_proxy(":memory:"), hold=60)
    events = [{**RAW, "start_time": T0 + i} for i in range(3)]
    obs.post({"events": events})
    assert len(obs._recent) == 2
    assert obs.post(events[2])[1] == {"accepted": 0, "repeated": 1}
    assert obs.post(events[0])[1] == {"accepted": 1}  # the oldest was forgotten
    obs.close()


# -- the worker: what fails, and what it must survive --------------------------------------------

def test_a_failed_request_is_a_failure_row_at_its_own_time(tmp_path):
    traffic = _traffic(3, n_turns=3)
    events = [_event(e) for e in traffic]
    events[1] = {**events[1], "status": 429, "response": {"error": {"type": "rate_limit_error"}}}
    _, stats = _observed(events, str(tmp_path / "o.db"), hold=0)
    assert stats["recorded"] == 2 and stats["failed"] == 1 and stats["pending"] == 0
    with Ledger(str(tmp_path / "o.db")).reader() as conn:
        rows = conn.execute("SELECT status, error, recorded_at FROM entries ORDER BY recorded_at").fetchall()
    assert tuple(rows[1]) == (429, "rate_limit_error", traffic[1]["end"])


@pytest.mark.parametrize("where", ["prepare", "response_started", "finalize_safely"])
def test_a_crash_on_one_event_leaves_the_others_recorded(tmp_path, monkeypatch, where):
    traffic = _traffic(3, n_turns=3)
    proxy = _proxy(str(tmp_path / "o.db"))
    real, calls = getattr(proxy, where), []

    def once(*a, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return real(*a, **kw)
    monkeypatch.setattr(proxy, where, once)
    _, stats = _observed([_event(e) for e in traffic], str(tmp_path / "o.db"), proxy=proxy)
    assert (stats["failed"], stats["recorded"]) == (1, 2)
    assert stats["pending"] == stats["pending_bytes"] == 0
    assert len(_rows(str(tmp_path / "o.db"))) == 2


def test_flush_gives_up_at_its_timeout():
    obs = Observer(_proxy(":memory:"), hold=60)
    obs.post(RAW)
    assert obs.flush(0.05) is False and obs.pending() == 1
    obs.close()
    assert obs.pending() == 0


def test_an_observed_event_leaves_live_traffic_on_the_wall_clock(tmp_path):
    proxy = _proxy(str(tmp_path / "o.db"))
    proxy.observer.hold = 0
    proxy.observer.post(_event(_traffic(0, n_turns=1)[0]))
    assert proxy.observer.flush(5)
    before = time.time()
    ctx = proxy.prepare("openai", _body(random.Random(1), "openai", 2, 1, None), {"x-session-id": "live"})
    assert ctx["event_at"] is None and ctx["observed"] is False and ctx["sent_at"] >= before
    proxy.finalize(ctx, 200, _response("openai", 99, 20_000, 0))
    proxy.close()
    old, live = (r[-1] for r in _verdicts(str(tmp_path / "o.db")))
    assert old == _traffic(0, n_turns=1)[0]["end"]
    assert live >= before


# -- HTTP and the real command -------------------------------------------------------------------

def test_a_chunked_post_is_read_and_limited(monkeypatch):
    import http.client

    from prefixwise import proxy as proxy_mod
    proxy = _proxy(":memory:")
    srv, url = _serve(proxy)

    def chunked(data):
        conn = http.client.HTTPConnection(url[7:], timeout=10)
        conn.request("POST", "/api/v1/observe", iter([data[:40], data[40:]]), encode_chunked=True,
                     headers={"Transfer-Encoding": "chunked"})
        status = conn.getresponse().status
        conn.close()
        return status
    try:
        assert chunked(json.dumps(RAW).encode()) == 202
        monkeypatch.setattr(proxy_mod, "OBSERVE_MAX_BYTES", 60)
        assert chunked(json.dumps(RAW).encode()) == 413
    finally:
        srv.shutdown()
        proxy.close()


def test_an_internal_error_is_a_500_that_names_no_content(monkeypatch, capsys):
    proxy = _proxy(":memory:")
    srv, url = _serve(proxy)

    def boom(_payload):
        raise RuntimeError("secret prompt")
    monkeypatch.setattr(proxy.observer, "post", boom)
    try:
        code, reply = _post(url, RAW)
        assert code == 500 and "secret" not in json.dumps(reply)
        assert "secret" not in capsys.readouterr().err
    finally:
        srv.shutdown()
        proxy.close()


def test_a_client_that_hangs_up_mid_body_queues_nothing():
    import socket
    proxy = _proxy(":memory:")
    srv, url = _serve(proxy)
    host, port = url[7:].split(":")
    try:
        with socket.create_connection((host, int(port)), timeout=5) as sock:
            sock.sendall(b"POST /api/v1/observe HTTP/1.1\r\nHost: x\r\nContent-Length: 500\r\n\r\n{")
            sock.shutdown(socket.SHUT_WR)
            sock.recv(1000)
        assert _post(url, RAW)[0] == 202  # still serving
        assert proxy.observer.snapshot()["accepted"] == 1
    finally:
        srv.shutdown()
        proxy.close()


def test_serve_takes_the_token_from_the_environment_and_records_on_sigterm(tmp_path):
    import signal

    from test_serve_startup import SERVE, _started
    db = str(tmp_path / "s.db")
    proc, url, seen = _started([*SERVE, "--mock", "--ledger", db], tmp_path,
                               PREFIXWISE_OBSERVE_TOKEN="t0ken", PREFIXWISE_OBSERVE_HOLD_SECONDS="60")
    try:
        assert _post(url, RAW)[0] == 401
        assert _post(url, RAW, {"Authorization": "Bearer t0ken"}) == (202, {"accepted": 1})
    finally:
        proc.send_signal(signal.SIGTERM)  # the event is still held: shutdown records it
        watchdog = threading.Timer(20, proc.kill)
        watchdog.start()
        # From the same file object _started read the banner with: its read-ahead may already hold the
        # lines after the banner, which communicate() (reading the pipe itself) would never see.
        out = "".join(seen) + proc.stdout.read()
        proc.wait()
        watchdog.cancel()
    assert "POST /api/v1/observe" in out and "t0ken" not in out
    assert len(_rows(db)) == 1


def test_a_collector_observes_too_and_its_health_has_the_counts():
    import urllib.request
    coll = PrefixwiseProxy(ledger_path=":memory:", mock=True, collector_url="")
    coll.collect_only = True
    coll.observer.hold = 0
    srv, url = _serve(coll)
    try:
        assert _post(url, RAW)[0] == 202 and coll.observer.flush(5)
        with urllib.request.urlopen(url + "/health", timeout=5) as r:
            assert json.loads(r.read())["observe"]["recorded"] == 1
    finally:
        srv.shutdown()
        coll.close()
