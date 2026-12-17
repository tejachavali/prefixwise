"""NVIDIA Dynamo in front of vLLM workers (`--engine dynamo`).

Read from Dynamo's source (ai-dynamo/dynamo main f7333bfa, Dec 2026), and checked on 2026-12-17 against Dynamo 1.7.1's mocker (the 400 on a body session_id, the header's
session on BlockStored, events as maps); then run live with two real vLLM workers behind Dynamo 1.7.1
(experiments/e_dynamo/runs/2026-12-17-colab-l4-dynamo.md):
- its frontend rejects a body `session_id` ("Unsupported parameter(s)") but passes `vllm_xargs` to
  the worker (lib/frontend/protocols/src/openai/validate.rs, PASSTHROUGH_EXTRA_FIELDS);
- the worker hands vLLM the session it read from headers (agents.rs `agent_context_header_values`,
  components/src/dynamo/vllm/handlers.py), and vLLM stamps it on BlockStored.
So Prefixwise sends `vllm_xargs` and joins on the session Dynamo will read from the headers that go
upstream. It sends no session header of its own unless asked: with Dynamo's session affinity on, one
pins the session to a worker, which would change routing."""

import time

import pytest

from prefixwise.proxy import PrefixwiseProxy, dynamo_session

msgspec = pytest.importorskip("msgspec")
zmq = pytest.importorskip("zmq")

BODY = {"model": "Qwen/Qwen3-4B", "messages": [{"role": "system", "content": "You are a careful assistant. " * 40},
                                               {"role": "user", "content": "Hi"}]}
NEXT = {**BODY, "messages": BODY["messages"] + [{"role": "assistant", "content": "Hello."},
                                                {"role": "user", "content": "And?"}]}


def proxy(monkeypatch, kv_events=None, header=False):
    monkeypatch.delenv("PREFIXWISE_PASS_HEADERS", raising=False)
    monkeypatch.setenv("PREFIXWISE_DYNAMO_SESSION_HEADER", "1" if header else "")
    p = PrefixwiseProxy(upstream_url="http://unused", api_key="k", engine="dynamo", kv_events=kv_events)
    seen = []

    def fake(provider, body, request_id, session_id, client_headers, api="chat"):
        seen.append((dict(body), p._passed(client_headers, provider)))
        return 200, {"id": request_id, "usage": {"prompt_tokens": 4000, "completion_tokens": 1,
                                                 "prompt_tokens_details": {"cached_tokens": 0}}}
    p._forward = fake
    return p, seen


# -- which session Dynamo reads ---------------------------------------------------------

def test_dynamo_reads_its_own_header_first_then_the_agents_headers_in_order():
    assert dynamo_session({"x-dynamo-session-id": " d ", "thread-id": "t", "x-session-id": "s"}) == "d"
    assert dynamo_session({"thread-id": "t", "x-session-id": "s"}) == "t"  # Codex before OpenCode
    assert dynamo_session({"x-session-id": "s", "x-session-affinity": "a"}) == "s"
    assert dynamo_session({"x-session-affinity": "a"}) == "a"
    # Claude Code: a subagent's own id, else the session's
    assert dynamo_session({"x-claude-code-session-id": "c", "x-claude-code-agent-id": "sub", "thread-id": "t"}) == "sub"
    assert dynamo_session({"x-claude-code-session-id": "c", "thread-id": "t"}) == "c"
    assert dynamo_session({"x-dynamo-session-id": "  ", "x-session-id": "s"}) == "s"  # blank is absent
    assert dynamo_session({"x-unrelated": "u"}) is None


# -- what goes upstream ---------------------------------------------------------------

def test_no_body_session_id_but_vllm_xargs_and_the_clients_session_header(monkeypatch, tmp_path):
    p, seen = proxy(monkeypatch, kv_events="tcp://127.0.0.1:1")
    try:
        p.handle("openai", dict(BODY, vllm_xargs={"priority": 1}), {"x-dynamo-session-id": "conv-7"})
        body, headers = seen[0]
        assert "session_id" not in body  # Dynamo answers 400 to it
        assert body["vllm_xargs"] == {"priority": 1, "kv_cache_report_mode": "full"}
        assert headers["x-dynamo-session-id"] == "conv-7"
    finally:
        p.engine_events.stop()


def test_without_a_session_header_nothing_is_added(monkeypatch):
    p, seen = proxy(monkeypatch, kv_events="tcp://127.0.0.1:1")
    try:
        p.handle("openai", dict(BODY), {"x-prefixwise-session-id": "mine"})
        body, headers = seen[0]
        assert "session_id" not in body and "vllm_xargs" not in body
        assert "x-dynamo-session-id" not in headers  # it would pin the session with affinity on
    finally:
        p.engine_events.stop()


def test_opt_in_sends_prefixwises_session_as_dynamos(monkeypatch):
    p, seen = proxy(monkeypatch, kv_events="tcp://127.0.0.1:1", header=True)
    try:
        p.handle("openai", dict(BODY), {"x-prefixwise-session-id": "mine"})
        body, headers = seen[0]
        assert headers["x-dynamo-session-id"] == "mine"
        assert body["vllm_xargs"] == {"kv_cache_report_mode": "full"}
        assert any("pins" in n for n in p.engine_notes)
        # the client's own header still wins
        p.handle("openai", dict(BODY), {"x-prefixwise-session-id": "mine", "thread-id": "codex-1"})
        assert seen[1][1]["thread-id"] == "codex-1" and "x-dynamo-session-id" not in seen[1][1]
        # a session id that cannot be a header value (urllib sends latin-1) is not sent, and the request still goes
        p.handle("openai", dict(BODY, session_id="会话-1"), {})
        assert "x-dynamo-session-id" not in seen[2][1] and "vllm_xargs" not in seen[2][0]
        seen.pop()
        # never the default session: every unnamed request would share one pinned key
        p.handle("openai", dict(BODY), {})
        assert "x-dynamo-session-id" not in seen[2][1] and "vllm_xargs" not in seen[2][0]
    finally:
        p.engine_events.stop()


def test_dynamo_is_a_router_so_evictions_are_never_inferred(monkeypatch):
    p, _ = proxy(monkeypatch)
    assert p.engine_caches >= 2


def test_kv_events_auto_is_refused_and_dns_is_allowed(monkeypatch):
    monkeypatch.delenv("PREFIXWISE_KV_EVENTS", raising=False)
    with pytest.raises(ValueError, match="dynamo"):
        PrefixwiseProxy(upstream_url="http://unused", engine="dynamo", kv_events="auto")
    p = PrefixwiseProxy(upstream_url="http://unused", engine="dynamo",
                        kv_events="dns+tcp://localhost:20080")
    p.engine_events.stop()


# -- the join, over the wire ----------------------------------------------------------

class EventBatch(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
    ts: float
    events: list
    data_parallel_rank: int | None = None


def test_the_session_dynamo_read_is_joined_with_the_workers_events(monkeypatch):
    """Events as Dynamo 1.7.1's mocker sent them in a run (`--zmq-kv-events-ports`): topic "", maps tagged by
    "type", no medium. The decoder already reads maps (vLLM >= 0.23.1 sends them too)."""
    pub = zmq.Context.instance().socket(zmq.PUB)
    port = pub.bind_to_random_port("tcp://127.0.0.1")
    seq = iter(range(1, 10**6))
    enc = msgspec.msgpack.Encoder()

    def send(*events):
        pub.send_multipart([b"", next(seq).to_bytes(8, "big"),
                            enc.encode(EventBatch(ts=time.time(), events=list(events)))])

    def stored(hashes, session):
        return {"type": "BlockStored", "block_hashes": hashes, "parent_block_hash": None,
                "token_ids": [1] * 16 * len(hashes), "block_size": 16, "group_idx": 0, "session_id": session}

    p, _ = proxy(monkeypatch, kv_events=f"tcp://127.0.0.1:{port}")
    try:
        ev = p.engine_events
        end = time.time() + 5
        while ev.snapshot()["batches"] == 0 and time.time() < end:
            send()
            time.sleep(0.02)
        h = {"x-prefixwise-session-id": "agent-7", "x-dynamo-session-id": "conv-7"}
        assert p.handle("openai", dict(BODY), h)[0]["cause"] == "first_write"
        send(stored([111, 222, 333], "conv-7"), {"type": "BlockRemoved", "block_hashes": [111, 222], "group_idx": 0})
        end = time.time() + 5
        while ev.snapshot()["stored"] < 3 and time.time() < end:
            time.sleep(0.02)
        time.sleep(0.1)
        assert p.handle("openai", dict(NEXT), h)[0]["cause"] == "evicted"  # confirmed, never inferred
    finally:
        p.engine_events.stop()
        pub.close(0)


def test_the_cli_takes_engine_dynamo_and_the_opt_in(monkeypatch):
    from prefixwise import cli
    monkeypatch.delenv("PREFIXWISE_DYNAMO_SESSION_HEADER", raising=False)
    args = cli.build_parser().parse_args(["serve", "--upstream", "http://dynamo:8000", "--engine", "dynamo",
                                          "--kv-events", "dns+tcp://vllm-kv:20080", "--dynamo-session-header"])
    assert args.engine == "dynamo"
    cli._pass_headers(args)
    import os
    assert os.environ["PREFIXWISE_DYNAMO_SESSION_HEADER"] == "1"
    # an explicit engine is never probed
    assert cli._detect_engine("http://dynamo:8000", "dynamo", None, None)[0] == "dynamo"


# -- review fixes ---------------------------------------------------------------------

def test_claude_codes_session_headers_reach_dynamo_and_are_joined(monkeypatch):
    # Without them upstream Dynamo reads no session (no claim) and its session affinity routes differently.
    p, seen = proxy(monkeypatch, kv_events="tcp://127.0.0.1:1")
    try:
        p.handle("openai", dict(BODY), {"x-claude-code-session-id": "cc-1", "x-claude-code-agent-id": "sub-1",
                                        "x-session-affinity": "aff", "x-dynamo-parent-session-id": "par"})
        body, headers = seen[0]
        assert headers["x-claude-code-session-id"] == "cc-1" and headers["x-claude-code-agent-id"] == "sub-1"
        assert headers["x-session-affinity"] == "aff" and headers["x-dynamo-parent-session-id"] == "par"
        assert body["vllm_xargs"] == {"kv_cache_report_mode": "full"}
    finally:
        p.engine_events.stop()


def test_dynamos_routing_headers_go_to_a_self_hosted_engine_only(monkeypatch):
    monkeypatch.delenv("PREFIXWISE_PASS_HEADERS", raising=False)
    hosted = PrefixwiseProxy(upstream_url="https://api.anthropic.com", api_key="k")
    assert "x-session-affinity" not in hosted._passed({"x-session-affinity": "a"}, "anthropic")


def test_a_header_value_dynamo_cannot_read_is_skipped_as_dynamo_does():
    # Dynamo reads headers with to_str(), which fails on non-ASCII, and falls through to the next header.
    assert dynamo_session({"x-dynamo-session-id": "会话", "x-session-id": "s"}) == "s"


def test_the_opt_in_header_is_taken_back_when_vllm_xargs_is_refused(monkeypatch):
    p, seen = proxy(monkeypatch, kv_events="tcp://127.0.0.1:1", header=True)
    calls = []

    def refuse_once(provider, body, request_id, session_id, client_headers, api="chat"):
        calls.append((dict(body), p._passed(client_headers, provider)))
        if "vllm_xargs" in body:
            return 400, {"message": "Validation: Unsupported parameter(s): `vllm_xargs`"}
        return 200, {"id": request_id, "usage": {"prompt_tokens": 4000, "completion_tokens": 1,
                                                 "prompt_tokens_details": {"cached_tokens": 0}}}
    p._forward = refuse_once
    try:
        p.handle("openai", dict(BODY), {"x-prefixwise-session-id": "mine"})
        body, headers = calls[-1]
        assert "vllm_xargs" not in body and "x-dynamo-session-id" not in headers  # no pin without a claim
    finally:
        p.engine_events.stop()


def test_the_note_says_nothing_is_joined_without_kv_events(monkeypatch):
    p, _ = proxy(monkeypatch)
    assert not any("joined" in n for n in p.engine_notes)
