"""Several vLLM KV caches (data-parallel ranks, replicas behind a router): which one served each
request comes from the KV events themselves, so a request sent away from its cached prefix is a
confirmed routing miss, and nothing else is claimed without evidence."""

import http.server
import json
import threading
import time

import pytest

msgspec = pytest.importorskip("msgspec")
zmq = pytest.importorskip("zmq")

from prefixwise.classifier import MissCause, RequestSnapshot, classify
from prefixwise.engines import NOTHING, EngineFleet
from prefixwise.proxy import PrefixwiseProxy
from test_engine_join import BODY, NEXT, ENC, BlockRemoved, EventBatch, decoded, stored, wait_for


def fleet(n=2):
    return EngineFleet([(f"rank {i}", f"tcp://127.0.0.1:{5557 + i}") for i in range(n)])


def turn(f, session, cached, served_by, *events, prompt=None, elsewhere=()):
    """Send the session's next request; `served_by` reports `events` while it is in flight."""
    token = f.request_sent(session)
    for e in events:
        f.sources[served_by].handle(decoded(e))
    for i, e in elsewhere:
        f.sources[i].handle(decoded(e))
    return f.request_done(token, cached, prompt)


def test_a_request_sent_away_from_its_cached_prefix_is_a_confirmed_routing_miss():
    f = fleet()
    assert turn(f, "s", 0, 0, stored([1, 2, 3, 4], "s")) == NOTHING  # first turn
    # Turn 2 went to rank 1, which had nothing (cached 0) and computed the same blocks again;
    # rank 0 still holds all four.
    assert turn(f, "s", 0, 1, stored([1, 2, 3, 4, 5], "s")) == (None, None, ("rank 0", "rank 1", 4))


def test_the_same_cache_twice_keeps_that_caches_own_verdict():
    f = fleet()
    turn(f, "s", 0, 1, stored([1, 2, 3, 4], "s"))
    f.sources[1].handle(decoded(BlockRemoved(block_hashes=[1], medium="GPU")))
    assert turn(f, "s", 0, 1, stored([1, 2, 3, 4, 5], "s")) == (1, 0)  # evicted where it was cached
    assert turn(f, "s", 0, 1, stored([1, 2, 3, 4, 5, 6], "s")) == (0, 5)  # resident: not an eviction


def test_no_claim_without_evidence():
    f = fleet(3)
    turn(f, "s", 0, 0, stored([1, 2, 3, 4], "s"))
    # The previous cache lost the block where the read stopped: not a routing miss to claim.
    f.sources[0].handle(decoded(BlockRemoved(block_hashes=[1], medium="GPU")))
    assert turn(f, "s", 0, 2, stored([21, 22], "s")) == NOTHING
    turn(f, "t", 0, 0, stored([31, 32, 33], "t"))
    assert turn(f, "t", 0, 1) == NOTHING  # no cache reported the request: which one served it is unknown
    turn(f, "u", 0, 0, stored([41, 42], "u"))
    assert turn(f, "u", 0, 1, stored([51], "u"), elsewhere=[(2, stored([52], "u"))]) == NOTHING  # two caches
    turn(f, "v", 0, 0, stored([61, 62], "v"))
    assert turn(f, "v", 2000, 1, stored([71], "v"), prompt=3000) == NOTHING  # a hit is never examined


def test_unsafe_residency_gets_no_claim():
    f = fleet()
    turn(f, "s", 0, 0, stored([1, 2, 3], "s"))
    token = f.request_sent("s")
    f.sources[0].stats["dropped_messages"] += 1  # a removal on the previous cache may have been lost
    f.sources[1].handle(decoded(stored([9], "s")))
    assert f.request_done(token, 0) == NOTHING
    g = fleet()
    turn(g, "s", 0, 0, stored([1, 2, 3], "s"))
    g.sources[0].hybrid = True  # sliding-window layers: a resident full-attention block proves nothing
    assert turn(g, "s", 0, 1, stored([9], "s")) == NOTHING
    h = fleet()
    turn(h, "s", 0, 0, stored([1, 2, 3], "s"))
    first, second = h.request_sent("s"), h.request_sent("s")  # two requests of the session in flight
    h.sources[1].handle(decoded(stored([9], "s")))
    assert h.request_done(second, 0) == NOTHING and h.request_done(first, 0) == NOTHING


def test_the_classifier_names_a_routing_miss_and_never_infers_an_eviction_across_caches():
    def snap(**kw):
        return RequestSnapshot(blocks=[], prompt_tokens=4000, cached_tokens=0, model="m", engine=True, **kw)
    prev = snap()
    routed = classify(prev, snap(engine_caches=2, routed=("rank 0", "rank 1", 4)))
    assert routed.cause == MissCause.ROUTING_MISS and "served by rank 1, while rank 0" in routed.evidence
    unknown = classify(prev, snap(engine_caches=2))
    assert unknown.cause == MissCause.UNKNOWN and "2 KV caches" in unknown.evidence
    assert classify(prev, snap()).cause == MissCause.EVICTED  # one engine: still inferred, as before


# -- over the wire: two vLLM replicas' KV-event streams --------------------------------------


@pytest.fixture
def publishers():
    pubs = []

    def make():
        pub = zmq.Context.instance().socket(zmq.PUB)
        port = pub.bind_to_random_port("tcp://127.0.0.1")
        seq = iter(range(1, 10**6))

        def send(*events):
            pub.send_multipart([b"kv-events", next(seq).to_bytes(8, "big"),
                                ENC.encode(EventBatch(ts=time.time(), events=list(events)))])
        send.port = port
        send.endpoint = f"tcp://127.0.0.1:{port}"
        send.close = lambda: pub.close(0)
        pubs.append(pub)
        return send
    yield make
    for pub in pubs:
        pub.close(0)


def run_two_turns(p, a, b):
    """Turn 1 is served by replica a, turn 2 by replica b."""
    seen, cached = [], [0, 0]

    def fake(provider, body, request_id, session_id, client_headers, api="chat"):
        seen.append(dict(body))
        return 200, {"id": request_id, "usage": {"prompt_tokens": 4000, "completion_tokens": 1,
                                                 "prompt_tokens_details": {"cached_tokens": cached.pop(0)}}}
    p._forward = fake
    for send, src in ((a, p.engine_events.sources[0]), (b, p.engine_events.sources[1])):
        assert wait_for(lambda: (send(), src.snapshot()["batches"] > 0)[1])  # subscriptions propagated
    h = {"x-prefixwise-session-id": "agent-7"}
    try:
        assert p.handle("openai", dict(BODY), h)[0]["cause"] == "first_write"
        a(stored([111, 222, 333], "agent-7"))  # turn 1's prefix, cached on a
        assert wait_for(lambda: p.engine_events.sources[0].snapshot()["stored"] >= 3)
        orig = p._forward

        def second(*args, **kw):  # replica b serves turn 2 and reports its blocks while it runs
            b(stored([111, 222, 333, 444], "agent-7"))  # b computes the same prefix again
            wait_for(lambda: p.engine_events.sources[1].snapshot()["stored"] >= 4)
            return orig(*args, **kw)
        p._forward = second
        res = p.handle("openai", dict(NEXT), h)[0]
        assert seen[1]["session_id"] == "agent-7"
        return res
    finally:
        p.engine_events.stop()


def test_replicas_behind_a_router_by_comma_separated_endpoints(publishers):
    a, b = publishers(), publishers()
    p = PrefixwiseProxy(upstream_url="http://unused", api_key="k", engine="vllm",
                        kv_events=f"{a.endpoint}, {b.endpoint}")
    assert p.engine_caches == 2
    res = run_two_turns(p, a, b)
    assert res["cause"] == "routing_miss" and f"served by 127.0.0.1:{b.port}" in res["evidence"]


def test_auto_discovers_every_data_parallel_rank(publishers):
    a, b = publishers(), publishers()
    ranks = {"0": {"enable_kv_cache_events": True, "publisher": "zmq", "endpoint": f"tcp://*:{a.port}", "topic": ""},
             "1": {"enable_kv_cache_events": True, "publisher": "zmq", "endpoint": f"tcp://*:{b.port}", "topic": ""}}

    class Vllm(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            out = json.dumps(ranks if self.path == "/kv_event_sources" else {}).encode()
            self.send_response(200 if self.path == "/kv_event_sources" else 404)
            self.send_header("content-length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Vllm)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        p = PrefixwiseProxy(upstream_url=f"http://127.0.0.1:{srv.server_address[1]}/v1", api_key="k",
                            engine="vllm", kv_events="auto")
    finally:
        srv.shutdown()
    assert p.engine_caches == 2 and [s.endpoint for s in p.engine_events.sources] == [a.endpoint, b.endpoint]
    res = run_two_turns(p, a, b)
    assert res["cause"] == "routing_miss" and "served by rank 1, while rank 0" in res["evidence"]


def test_auto_without_the_endpoint_says_so_and_stays_inferred():
    p = PrefixwiseProxy(upstream_url="http://127.0.0.1:9/v1", api_key="k", engine="vllm", kv_events="auto")
    assert p.engine_events is None and any("/kv_event_sources" in n for n in p.engine_notes)


def test_several_sglang_endpoints_are_refused_but_auto_is_not():
    with pytest.raises(ValueError, match="--kv-events auto"):
        PrefixwiseProxy(upstream_url="http://unused", engine="sglang", kv_events="tcp://a:1,tcp://b:2")
    p = PrefixwiseProxy(upstream_url="http://127.0.0.1:9", engine="sglang", kv_events="auto")
    assert p.engine_events is None and any("server_info" in n for n in p.engine_notes)


# -- review findings: each must make no claim (or the right one) --------------------------------


def test_a_prefix_that_changed_where_the_read_stopped_is_not_a_routing_miss():
    """Rank 1 has a shared system prompt (blocks 1, 2) from another session; turn 2 was rendered
    differently from block 2 on. Rank 0 still holding the old block 2 proves nothing."""
    f = fleet()
    turn(f, "s", 0, 0, stored([1, 2, 3, 4], "s"))
    f.sources[1].handle(decoded(stored([1, 2], "other")))
    assert turn(f, "s", 32, 1, stored([1, 2, 902, 903], "s")) == NOTHING


def test_a_side_call_served_elsewhere_is_not_the_prefix_the_main_thread_needs():
    f = fleet()
    turn(f, "s", 0, 0, stored([1, 2, 3, 4], "s"))
    turn(f, "s", 0, 1, stored([77], "s"))  # a title call of the same session, on rank 1
    assert turn(f, "s", 0, 0, stored([1, 2, 3, 4, 5], "s")) == NOTHING


def test_each_request_is_judged_by_its_own_reports_not_the_next_ones():
    """Streaming: turn N+1 can be sent before turn N is judged."""
    f = fleet()
    turn(f, "s", 0, 1, stored([1, 2, 3], "s"))              # N-1 on rank 1
    n = f.request_sent("s")
    f.sources[0].handle(decoded(stored([1, 2, 3, 4], "s")))  # N on rank 0
    n1 = f.request_sent("s")
    f.sources[1].handle(decoded(stored([1, 2, 3, 4, 5], "s")))  # N+1 on rank 1
    f.sources[1].handle(decoded(BlockRemoved(block_hashes=[1], medium="GPU")))
    assert f.request_done(n, 0) == NOTHING  # never "evicted on rank 1": N ran on rank 0
    f.discard(n1)


def test_a_hit_returns_at_once_and_a_stream_behind_claims_nothing():
    f = fleet()
    turn(f, "s", 0, 0, stored([1, 2, 3, 4], "s"))
    for src in f.sources:
        src._settle = lambda *a, **k: (_ for _ in ()).throw(AssertionError("waited on a hit"))
    token = f.request_sent("s")
    f.sources[0].handle(decoded(stored([1, 2, 3, 4, 5], "s")))
    assert f.request_done(token, 3000, 4000) == NOTHING
    g = fleet()
    turn(g, "s", 0, 0, stored([1, 2, 3, 4], "s"))
    g.sources[0]._settle = lambda *a, **k: False  # rank 0's stream did not catch up
    assert turn(g, "s", 0, 1, stored([1, 2, 3, 4, 5], "s")) == NOTHING


def test_a_previous_request_two_caches_reported_is_not_judged():
    f = fleet(3)
    token = f.request_sent("s")
    f.sources[0].handle(decoded(stored([1, 2, 3], "s")))
    f.sources[1].handle(decoded(stored([1, 2, 3], "s")))  # a retried or hedged request
    f.request_done(token, 0)
    assert turn(f, "s", 0, 2, stored([1, 2, 3, 4], "s")) == NOTHING


def test_held_here_never_examines_a_hit():
    f = fleet()
    turn(f, "s", 0, 0, stored(list(range(1, 9)), "s"))
    token = f.sources[0].request_sent("s")
    assert f.sources[0].held_here(token, 64, 100, ((0, 5), 16)) is None  # 64 of 100 cached: a hit


def test_a_replica_that_went_away_holds_nothing(publishers):
    a, b = publishers(), publishers()
    f = EngineFleet([("a", a.endpoint), ("b", b.endpoint)]).start()
    try:
        for send, src in ((a, f.sources[0]), (b, f.sources[1])):
            assert wait_for(lambda: (send(), src.snapshot()["batches"] > 0)[1])
        token = f.request_sent("s")
        a(stored([1, 2, 3], "s"))
        assert wait_for(lambda: f.sources[0].snapshot()["stored"] >= 3)
        f.request_done(token, 0)
        a.close()  # replica a crashed, or was scaled down
        assert wait_for(lambda: f.sources[0].snapshot()["disconnects"] >= 1)
        assert f.snapshot()["connected"] is False
        token = f.request_sent("s")
        b(stored([1, 2, 3, 4], "s"))
        assert wait_for(lambda: f.sources[1].snapshot()["stored"] >= 4)
        assert f.request_done(token, 0) == NOTHING  # failover, not a routing miss
    finally:
        f.stop()


def test_ipv6_endpoints_are_bracketed():
    from prefixwise.proxy import _reachable
    assert _reachable("tcp://*:5558", "::1") == "tcp://[::1]:5558"
    assert _reachable("tcp://*:5558", "10.0.0.5") == "tcp://10.0.0.5:5558"
    assert _reachable("tcp://10.0.0.9:5557", "10.0.0.5") == "tcp://10.0.0.9:5557"


# -- a replica the fleet does not watch (autoscaled in later, or left out of --kv-events) -----------
# Its turns arrive as requests no watched cache reports. Nothing may be claimed on them, nor on the
# turn after, whichever cache serves it.


def test_a_turn_on_an_unwatched_replica_gets_no_claim():
    f = fleet()
    turn(f, "s", 0, 0, stored([1, 2, 3, 4], "s"))
    assert turn(f, "s", 0, 0) == NOTHING  # served by the unwatched replica: no watched cache reported it


def test_the_turn_back_from_an_unwatched_replica_gets_no_claim():
    for back_on in (0, 1):  # the cache that served turn 1, or the other watched one
        f = fleet()
        turn(f, "s", 0, 0, stored([1, 2, 3, 4], "s"))
        turn(f, "s", 0, 0)  # unwatched replica
        assert turn(f, "s", 0, back_on, stored([1, 2, 3, 4, 5], "s")) == NOTHING


def test_a_session_that_starts_on_an_unwatched_replica_gets_no_claim():
    f = fleet()
    turn(f, "s", 0, 0)  # unwatched replica
    assert turn(f, "s", 0, 1, stored([1, 2, 3, 4], "s")) == NOTHING


def test_one_watched_cache_with_an_unwatched_replica_beside_it_makes_a_wrong_claim():
    """Misuse, pinned so it is not mistaken for safe: one --kv-events stream behind a router with
    more replicas is judged as one engine. A turn sent to the unwatched replica comes out as
    'still resident' (the prefix changed) although it was a routing miss. List every replica."""
    from prefixwise.engines import EngineEvents
    one = EngineEvents("tcp://127.0.0.1:5557")
    token = one.request_sent("s")
    one.handle(decoded(stored([1, 2, 3, 4], "s")))
    one.request_done(token, 0)
    token = one.request_sent("s")  # the unwatched replica serves it: no events here
    assert one.request_done(token, 0, 4000) == (0, 4)


# -- a fleet whose replicas come and go (autoscaling: --kv-events dns+tcp://) ------------------------


def dynamic(*labels):
    f = EngineFleet([(label, f"tcp://127.0.0.1:{6100 + i}") for i, label in enumerate(labels)], dynamic=True)
    return f


def src(f, label):
    return f.sources[f.labels.index(label)]


def test_a_dynamic_fleet_may_start_with_no_cache_or_one():
    empty = dynamic()
    assert empty.request_done(empty.request_sent("s"), 0, 4000) == NOTHING
    f = dynamic("a")
    turn(f, "s", 0, 0, stored([1, 2, 3, 4], "s"))
    f.sources[0].handle(decoded(BlockRemoved(block_hashes=[1], medium="GPU")))
    assert turn(f, "s", 0, 0, stored([1, 2, 3, 4, 5], "s")) == (1, 0)  # it reported the request: its own verdict
    assert turn(f, "s", 0, 0) == NOTHING  # no watched cache reported it: never a one-engine guess


def test_a_replica_that_joins_is_judged_from_the_next_request():
    f = dynamic("a", "b")
    turn(f, "s", 0, 0, stored([1, 2, 3, 4], "s"))
    f.add("c", "tcp://127.0.0.1:6199")
    assert turn(f, "s", 0, f.labels.index("c"), stored([1, 2, 3, 4, 5], "s")) == (None, None, ("a", "c", 4))


def test_a_request_in_flight_when_a_replica_joins_or_leaves_gets_no_claim():
    f = dynamic("a", "b")
    turn(f, "s", 0, 0, stored([1, 2, 3, 4], "s"))
    token = f.request_sent("s")
    f.add("c", "tcp://127.0.0.1:6199")
    src(f, "c").handle(decoded(stored([1, 2, 3, 4, 5], "s")))
    assert f.request_done(token, 0) == NOTHING
    g = dynamic("a", "b", "c")
    turn(g, "s", 0, 0, stored([1, 2, 3, 4], "s"))
    token = g.request_sent("s")
    src(g, "b").handle(decoded(stored([1, 2, 3, 4, 5], "s")))
    g.remove("c")
    assert g.request_done(token, 0) == NOTHING


def test_a_replica_that_leaves_and_comes_back_starts_empty():
    f = dynamic("a", "b")
    turn(f, "s", 0, f.labels.index("b"), stored([1, 2, 3, 4], "s"))
    f.remove("b")
    f.add("b", "tcp://127.0.0.1:6101")  # a pod IP reused by a new replica
    assert turn(f, "s", 0, f.labels.index("a"), stored([1, 2, 3, 4, 5], "s")) == NOTHING


def test_a_joining_replica_counts_only_once_connected():
    f = dynamic("a")
    turn(f, "s", 0, 0, stored([1, 2, 3, 4], "s"))
    f.add("c", "tcp://127.0.0.1:6199")
    c = src(f, "c")
    c._thread, c._connected = threading.Thread(target=lambda: None), False  # subscribing, not connected yet
    c._drained_at = f.sources[0]._drained_at = time.time() + 60
    assert turn(f, "s", 0, f.labels.index("c"), stored([1, 2, 3, 4, 5], "s")) == NOTHING
    c._connected = True
    turn(f, "t", 0, 0, stored([11, 12, 13], "t"))
    assert turn(f, "t", 0, f.labels.index("c"), stored([11, 12, 13, 14], "t")) == (None, None, ("a", "c", 3))


def test_a_static_fleet_still_needs_two_caches_and_add_and_remove_are_counted():
    with pytest.raises(ValueError):
        EngineFleet([("a", "tcp://127.0.0.1:1")])
    f = dynamic("a", "b")
    f.add("c", "tcp://127.0.0.1:6199")
    f.add("c", "tcp://127.0.0.1:6199")  # already watched: no-op
    f.remove("a")
    f.remove("zz")  # unknown: no-op
    snap = f.snapshot()
    assert [c["label"] for c in snap["caches"]] == ["b", "c"] and (snap["joins"], snap["leaves"], snap["joining"]) == (1, 1, 0)


# -- --kv-events dns+tcp://NAME:PORT: replicas found by DNS (a Kubernetes headless Service) ----------


def watched(f):
    return sorted(f.labels)


def test_dns_names_are_resolved_again_and_replicas_follow():
    answers = {"vllm.ns.svc": {"10.0.0.1"}}
    changes = []
    f = EngineFleet([], dynamic=True)
    f.watch_dns([("vllm.ns.svc", 5557)], lookup=lambda host, port: set(answers[host]),
                on_change=lambda n: changes.append(n))
    assert watched(f) == ["10.0.0.1:5557"] and f.sources[0].endpoint == "tcp://10.0.0.1:5557"
    answers["vllm.ns.svc"] = {"10.0.0.1", "10.0.0.2"}  # scaled up
    f.refresh_dns()
    assert watched(f) == ["10.0.0.1:5557", "10.0.0.2:5557"]
    answers["vllm.ns.svc"] = {"10.0.0.2"}  # scaled down
    f.refresh_dns()
    assert watched(f) == ["10.0.0.2:5557"] and changes == [1, 2, 1]
    snap = f.snapshot()
    assert (snap["joins"], snap["leaves"], snap["lookup_failures"]) == (2, 1, 0)


def test_a_failed_lookup_keeps_the_replicas_it_had():
    def lookup(host, port):
        raise OSError("no answer")
    f = EngineFleet([], dynamic=True)
    answers = {"a.svc": {"10.0.0.1"}}
    f.watch_dns([("a.svc", 5557)], lookup=lambda h, p: set(answers[h]))
    f._dns_lookup = lookup
    f.refresh_dns()
    assert watched(f) == ["10.0.0.1:5557"] and f.snapshot()["lookup_failures"] == 1


def test_an_empty_answer_removes_the_replicas_and_ipv6_is_bracketed():
    answers = {"a.svc": {"fd00::1"}}
    f = EngineFleet([], dynamic=True)
    f.watch_dns([("a.svc", 5557)], lookup=lambda h, p: set(answers[h]))
    assert watched(f) == ["[fd00::1]:5557"] and f.sources[0].endpoint == "tcp://[fd00::1]:5557"
    answers["a.svc"] = set()  # scaled to zero (a headless Service lists ready pods only)
    f.refresh_dns()
    assert watched(f) == []


def test_fixed_endpoints_beside_dns_names_are_never_removed():
    answers = {"a.svc": {"10.0.0.1"}}
    f = EngineFleet([("10.9.9.9:5557", "tcp://10.9.9.9:5557")], dynamic=True)
    f.watch_dns([("a.svc", 5557)], lookup=lambda h, p: set(answers[h]))
    answers["a.svc"] = set()
    f.refresh_dns()
    assert watched(f) == ["10.9.9.9:5557"]


def test_the_proxy_follows_dns_names_and_never_infers_an_eviction_from_one_replica(publishers, monkeypatch):
    import prefixwise.engines as engines
    a, b = publishers(), publishers()
    answers = {"ra.test": {"127.0.0.1"}, "rb.test": {"127.0.0.1"}}
    monkeypatch.setattr(engines, "_lookup", lambda host, port: set(answers[host]))
    p = PrefixwiseProxy(upstream_url="http://unused", api_key="k", engine="vllm",
                        kv_events=f"dns+tcp://ra.test:{a.port},dns+tcp://rb.test:{b.port}")
    assert p.engine_caches == 2 and p.engine_events.dynamic
    res = run_two_turns(p, a, b)
    assert res["cause"] == "routing_miss" and f"served by 127.0.0.1:{b.port}" in res["evidence"]
    answers["rb.test"] = set()
    p.engine_events.refresh_dns()
    assert len(p.engine_events.sources) == 1 and p.engine_caches == 2  # one replica now, still several caches
    p.engine_events.stop()
    with pytest.raises(ValueError):
        PrefixwiseProxy(upstream_url="http://unused", engine="sglang", kv_events="dns+tcp://a.svc:5557")
    with pytest.raises(ValueError):
        PrefixwiseProxy(upstream_url="http://unused", engine="vllm", kv_events="dns+tcp://a.svc")  # no port


def test_metrics_show_joins_leaves_and_joining():
    from prefixwise.prom import Metrics
    out = Metrics().render("vllm", {"connected": True, "joins": 3, "leaves": 1, "joining": 1, "lookup_failures": 2})
    assert "prefixwise_kv_events_joins_total 3" in out and "prefixwise_kv_events_leaves_total 1" in out
    assert "prefixwise_kv_events_joining 1" in out and "prefixwise_kv_events_lookup_failures_total 2" in out


def test_a_replica_that_never_connects_stops_blocking_claims_after_the_time_limit(monkeypatch):
    """One pod whose events port is blocked (a NetworkPolicy, a wrong port) must not turn off every
    claim for good: after JOIN_LIMIT seconds it stops counting as joining, and is counted as stalled.
    Its own turns still get no claim (it reports nothing)."""
    f = dynamic("a", "b")
    f.add("c", "tcp://127.0.0.1:6199")
    c = src(f, "c")
    c._thread, c._connected = threading.Thread(target=lambda: None), False
    for s in f.sources:
        s._drained_at = time.time() + 60
    turn(f, "s", 0, 0, stored([1, 2, 3, 4], "s"))
    assert turn(f, "s", 0, 1, stored([1, 2, 3, 4, 5], "s")) == NOTHING  # c still joining: no claims anywhere
    assert f.snapshot()["joining"] == 1 and f.snapshot()["stalled"] == 0
    monkeypatch.setattr(EngineFleet, "JOIN_LIMIT", 0.0)
    turn(f, "t", 0, 0, stored([11, 12, 13], "t"))
    assert turn(f, "t", 0, 1, stored([11, 12, 13, 14], "t")) == (None, None, ("a", "b", 3))
    assert f.snapshot()["joining"] == 0 and f.snapshot()["stalled"] == 1
    assert turn(f, "t", 0, f.labels.index("c")) == NOTHING  # served by the stalled pod: nothing reported, no claim
    c._connected = True  # it comes up after all: no longer stalled
    assert f.snapshot()["stalled"] == 0


def test_a_stream_that_never_connects_says_so_on_stderr(monkeypatch, capsys):
    """The first GPU run's failure: vLLM connected instead of binding, no event ever arrived, and every
    verdict was quietly unknown. Now the endpoint is named, with the usual causes."""
    from prefixwise.engines import EngineEvents
    monkeypatch.setattr(EngineEvents, "WARN_AFTER", 0.2)
    ev = EngineEvents("tcp://127.0.0.1:6198").start()  # nobody publishes there
    err = []
    try:
        assert wait_for(lambda: err.append(capsys.readouterr().err) or "not connected" in "".join(err), timeout=3)
    finally:
        ev.stop()
    text = "".join(err)
    assert "tcp://127.0.0.1:6198" in text and "tcp://*:" in text  # names the endpoint and the usual fix


def test_metrics_show_stalled_replicas():
    from prefixwise.prom import Metrics
    out = Metrics().render("vllm", {"connected": False, "joins": 2, "leaves": 0, "joining": 0, "stalled": 1,
                                    "lookup_failures": 0})
    assert "prefixwise_kv_events_stalled 1" in out


def test_the_warning_is_for_a_stream_that_never_connected(monkeypatch, capsys):
    """Said once, then once more when it connects; a stream that connected and later drops (a pod restart)
    gets no never-connected advice."""
    from prefixwise.engines import EngineEvents
    monkeypatch.setattr(EngineEvents, "WARN_AFTER", 30.0)
    ev = EngineEvents("tcp://127.0.0.1:6197")
    ev._watchdog(31)
    ev._watchdog(60)
    assert capsys.readouterr().err.count("not connected after 30 s") == 1
    ev._connected = True
    ev._watchdog(61)
    ev._watchdog(62)
    assert capsys.readouterr().err.count("connected") == 1
    ev._connected = False  # dropped later
    ev._watchdog(500)
    assert capsys.readouterr().err == ""
    up = EngineEvents("tcp://127.0.0.1:6196")
    up._connected = True
    up._watchdog(1)
    up._connected = False
    up._watchdog(500)
    assert capsys.readouterr().err == ""


def test_a_replica_found_before_start_gets_the_whole_limit_from_start():
    """DNS resolves before the fleet starts: the time limit counts from start, not from that lookup."""
    f = dynamic("a", "b")
    f.add("c", "tcp://127.0.0.1:6199")
    c = src(f, "c")
    c._joined_at -= 100  # found long before the fleet started
    c._thread, c._connected = threading.Thread(target=lambda: None), False
    f._started, f._started_at = True, time.monotonic()
    assert f.snapshot()["joining"] == 1 and f.snapshot()["stalled"] == 0


def test_the_turn_after_a_stalled_replica_gets_no_claim(monkeypatch):
    f = dynamic("a", "b")
    f.add("c", "tcp://127.0.0.1:6199")
    c = src(f, "c")
    c._thread, c._connected = threading.Thread(target=lambda: None), False
    for s in f.sources:
        s._drained_at = time.time() + 60
    monkeypatch.setattr(EngineFleet, "JOIN_LIMIT", 0.0)
    turn(f, "s", 0, 0, stored([1, 2, 3, 4], "s"))
    assert turn(f, "s", 0, f.labels.index("c")) == NOTHING  # on the stalled pod: nothing reported
    assert turn(f, "s", 0, 1, stored([1, 2, 3, 4, 5, 6], "s")) == NOTHING  # where was the previous turn? unknown
