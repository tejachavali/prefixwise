"""Conformance fixtures for other edges: what the Python edge records for a request, byte for byte.

    python tools/edge_fixtures.py            # (re)write tests/edge_fixtures/{cases,sequences}/*.json
    python tools/edge_fixtures.py --check    # regenerate in memory; exit 1 if any file differs

Each case is one turn as an edge sees it: the request body sent to the provider, its headers, the response, and the
clock. It runs through the real edge code path (`PrefixwiseProxy.prepare`, then `finalize`, or `record_failure` for
an error response), with the collector replaced by one that keeps the turn record, the clock and the request id
pinned, a fixed per-install key and a fixed segment salt. The file holds the input and what the edge built: the
blocks it extracted, their fingerprints, the request facts, the record (`TurnRecord.to_dict()`) and its wire bytes
(`json.dumps`, as `transport.HttpBackend` sends it).

A sequence is several turns through one edge, driven by events in a fixed order (sent, answer began, answer ended),
for what one turn's record says about the edge's other requests (run_sequence).

Another edge (the Rust crate in rust/prefixwise-edge) replays every case and produces the same wire
bytes. tests/test_edge_fixtures.py runs --check, so a change to the Python edge that changes a record shows up as a
fixture change in the same pull request. The bodies are built by hand in the shapes the tests and the providers'
docs use; none is a captured prompt.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import dataclasses
import json
import os
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from prefixwise import fingerprint  # noqa: E402
from prefixwise import proxy as proxy_mod  # noqa: E402
from prefixwise.ledger import LedgerEntry  # noqa: E402

OUT = ROOT / "tests" / "edge_fixtures"  # cases/ (one turn each) and sequences/ (several turns, one edge)
HMAC_KEY = "prefixwise-conformance-key"
SEGMENT_SALT = bytes(range(32)).hex()  # a fixed salt for segment digests (the edge makes a random one per process)
SEGMENT_SALT_ID = "c0ffee00c0ffee00"
EDGE = "prefixwise-conformance/1.0"
REQUEST_ID = "00000000-0000-4000-8000-000000000001"
SENT_AT = 1765432100.125
DONE_AT = 1765432103.5
LATENCY_MS = 3375.0


class _Keeper:
    """The collector, as far as the edge talks to it: keeps the turn record and answers nothing else."""

    remote = False

    def __init__(self):
        self.records = []

    def chain_parent(self, *a, **kw):
        return None

    def stitched_opening(self, previous_response_id, org=None):
        return None

    def _entry(self, rec):
        return LedgerEntry(session_id=rec.session_id, agent_id=rec.agent_id, provider=rec.provider, model=rec.model,
                           cause=None, prompt_tokens=0, cached_tokens=0, avoidable_tokens=0, avoidable_cost=None)

    def ingest(self, rec):
        self.records.append(rec)
        return {}, self._entry(rec)

    def ingest_failure(self, rec):
        self.records.append(rec)
        return self._entry(rec)


def inputs_of(case: dict) -> dict:
    """Everything a case's turn is made of, resolved once: what the edge is given and what the file records."""
    return {"provider": case["provider"], "api": case["api"], "body": case["body"], "headers": case["headers"],
            "status": case["status"], "payload": case["payload"], "hmac_key": case.get("hmac_key", HMAC_KEY),
            "segment_salt": SEGMENT_SALT, "segment_salt_id": SEGMENT_SALT_ID, "edge": case.get("edge", EDGE),
            "request_id": REQUEST_ID, "sent_at": SENT_AT, "done_at": DONE_AT,
            "latency_ms": case.get("latency_ms", LATENCY_MS), "stream": case.get("stream"),
            **({"ttft_ms": case["ttft_ms"]} if case.get("ttft_ms") is not None else {})}


@contextlib.contextmanager
def pinned(sent_at: float, request_id: str, salt: str, salt_id: str):
    """The clock at `sent_at`, the request id and the segment salt fixed, all put back afterwards. The edge reads the
    wall clock twice: when the request is sent (prepare) and when its response completes (finalize): `clock` moves
    it."""
    real_time, real_uuid4 = time.time, proxy_mod.uuid.uuid4
    old_salt, old_id = fingerprint._SEGMENT_SALT, fingerprint.SEGMENT_SALT_ID
    now = [sent_at]
    time.time = lambda: now[0]
    proxy_mod.uuid.uuid4 = lambda: uuid.UUID(request_id)
    fingerprint._SEGMENT_SALT, fingerprint.SEGMENT_SALT_ID = bytes.fromhex(salt), salt_id
    try:
        yield now
    finally:
        time.time, proxy_mod.uuid.uuid4 = real_time, real_uuid4
        fingerprint._SEGMENT_SALT, fingerprint.SEGMENT_SALT_ID = old_salt, old_id


def finalize(proxy, ctx: dict, status: int, payload) -> None:
    """finalize_safely, as the HTTP handler calls it (a response the edge cannot read is recorded as not_recorded),
    with its one line to stderr kept out of the output."""
    with contextlib.redirect_stderr(io.StringIO()):
        proxy.finalize_safely(ctx, status, payload)


def run_case(inputs: dict) -> dict:
    """The edge's record of one turn (see the module docstring). A fresh proxy each time: the edge keeps state
    across requests (prefixes in flight, other sessions' prefixes, message threads), and a case is one turn alone."""
    proxy = proxy_mod.PrefixwiseProxy(hmac_key=(inputs["hmac_key"] or "").encode(), mock=True, fixes="",
                                      collector_url="")
    proxy.collector = _Keeper()
    proxy.edge = inputs["edge"]
    with pinned(inputs["sent_at"], inputs["request_id"], inputs["segment_salt"], inputs["segment_salt_id"]) as clock:
        ctx = proxy.prepare(inputs["provider"], copy.deepcopy(inputs["body"]), dict(inputs["headers"]),
                            api=inputs["api"])
        clock[0] = inputs["done_at"]
        # What the HTTP handler sets around the upstream call (proxy.handle): the upstream time is given, and
        # Prefixwise's own time (measured from ctx["t0"]) is left out: overhead_ms is null in every fixture.
        ctx.pop("t0", None)
        ctx["upstream_ms"] = inputs["latency_ms"]
        if inputs.get("ttft_ms") is not None:  # (what the HTTP handler measures as a stream's first line arrives)
            ctx["ttft_ms"] = inputs["ttft_ms"]
        status, payload = inputs["status"], copy.deepcopy(inputs["payload"])
        if inputs["stream"] is not None:
            # A streamed answer, read line by line as the HTTP handler reads it (proxy.make_handler): an error
            # event, or a stream that ends before the model finished, is a failure; else its rebuilt payload.
            acc = proxy_mod.StreamAccumulator(inputs["provider"], api=inputs["api"])
            for line in inputs["stream"]:
                acc.feed(line.encode("utf-8"))
            failure = acc.error or (None if acc.complete else "upstream_dropped")
            if failure is not None:
                proxy.record_failure(ctx, status, error=failure)
            else:
                finalize(proxy, ctx, status, acc.payload)
        elif status >= 400:
            proxy.record_failure(ctx, status, payload)
        else:
            finalize(proxy, ctx, status, payload)
    rec, = proxy.collector.records
    # The body the edge judged, as finalize takes it (a message thread's request is judged as its conversation).
    judged = ctx.get("judge_body") if ctx.get("judge_body") is not None else ctx["forward_body"]
    return {
        "blocks": [[role, value] for role, value in proxy_mod.extract_blocks(judged, inputs["provider"])],
        "fingerprints": [dataclasses.asdict(b) for b in rec.blocks],
        "facts": dataclasses.asdict(rec.facts),
        "record": rec.to_dict(),
        "wire": json.dumps(rec.to_dict()),
    }


def fixture(case: dict) -> dict:
    inputs = inputs_of(case)
    return {"name": case["name"], "about": case["about"], "input": inputs, "expected": run_case(inputs)}


def run_sequence(inputs: dict) -> list[dict]:
    """The records one edge makes of several turns, driven by events in a fixed order: `send` (the request goes
    upstream: proxy.prepare at that time), `first_byte` (proxy.response_started) and `done` (finalize, or
    record_failure for an error, at that time); or `record` (sent and ended at the two times given, recorded only
    when it ended, as prefixwise.wrap records it). What one turn's record says about the others (a request with the same
    prefix still in flight, another session's write, another session's prefix that differs only in volatile values)
    depends on this order. One record per `done`, in that order."""
    proxy = proxy_mod.PrefixwiseProxy(hmac_key=(inputs["hmac_key"] or "").encode(), mock=True, fixes="",
                                      collector_url="")
    proxy.collector = _Keeper()
    proxy.edge = inputs["edge"]
    ctxs: dict = {}
    out = []
    turns = inputs["turns"]
    with pinned(0.0, REQUEST_ID, inputs["segment_salt"], inputs["segment_salt_id"]) as clock:
        for op, i, *at in inputs["events"]:
            turn = turns[i]
            if op == "send":
                clock[0] = at[0]
                proxy_mod.uuid.uuid4 = lambda rid=turn["request_id"]: uuid.UUID(rid)
                ctx = ctxs[i] = proxy.prepare(turn["provider"], copy.deepcopy(turn["body"]), dict(turn["headers"]),
                                              api=turn["api"])
                ctx.pop("t0", None)
            elif op == "record":
                # Recorded only when it ended, as prefixwise.wrap records (sdk.Recorder.record): prepared at its
                # end, then its send time set on its facts, its answer begun and finalized at once.
                sent, done = at
                clock[0] = done
                proxy_mod.uuid.uuid4 = lambda rid=turn["request_id"]: uuid.UUID(rid)
                ctx = ctxs[i] = proxy.prepare(turn["provider"], copy.deepcopy(turn["body"]), dict(turn["headers"]),
                                              api=turn["api"])
                ctx.pop("t0", None)
                ctx["span_start"], ctx["span_end"] = sent, done  # (sdk.Recorder.record, given its times)
                ctx["facts"].sent_at = sent
                proxy.response_started(ctx)
                status, payload = turn["status"], copy.deepcopy(turn["payload"])
                if status >= 400:
                    proxy.record_failure(ctx, status, payload)
                else:
                    finalize(proxy, ctx, status, payload)
                rec = proxy.collector.records[-1]
                out.append({"turn": i, "record": rec.to_dict(), "wire": json.dumps(rec.to_dict())})
            elif op == "first_byte":
                proxy.response_started(ctxs[i])
            elif op == "done":
                clock[0] = at[0]
                ctx = ctxs[i]  # (upstream_ms not set: latency_ms is null, as in a record without timings)
                status, payload = turn["status"], copy.deepcopy(turn["payload"])
                if status >= 400:
                    proxy.record_failure(ctx, status, payload)
                else:
                    finalize(proxy, ctx, status, payload)
                rec = proxy.collector.records[-1]
                out.append({"turn": i, "record": rec.to_dict(), "wire": json.dumps(rec.to_dict())})
            else:
                raise ValueError(op)
    return out


def sequence_fixture(case: dict) -> dict:
    inputs = {"hmac_key": HMAC_KEY, "segment_salt": SEGMENT_SALT, "segment_salt_id": SEGMENT_SALT_ID, "edge": EDGE,
              "turns": case["turns"], "events": case["events"]}
    return {"name": case["name"], "about": case["about"], "input": inputs, "expected": run_sequence(inputs)}


def render(data: dict) -> str:
    # ASCII only (every non-ASCII character escaped), so the file is exactly the characters the case holds,
    # lone surrogates included, whatever reads it.
    return json.dumps(data, indent=1, ensure_ascii=True) + "\n"


# -- the corpus -------------------------------------------------------------------------------------------------

HEADERS = {"x-api-key": "sk-ant-test-0001", "anthropic-version": "2023-06-01",
           "x-prefixwise-session-id": "conformance-session"}
OPENAI_HEADERS = {"authorization": "Bearer sk-test-0002", "x-prefixwise-session-id": "conformance-session"}
CC = {"type": "ephemeral"}  # a cache marker
CC_1H = {"type": "ephemeral", "ttl": "1h"}
LONG_SYSTEM = "You are a careful coding agent. Follow the repository's conventions.\n" * 60  # > 2 kB: segments
TOOLS = [
    {"name": "read_file", "description": "Read a file from the workspace.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"},
                                                       "limit": {"type": ["integer", "null"]}},
                      "required": ["path", "limit"]}},
    {"name": "run", "description": "Run a shell command.",
     "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}},
]
IMAGE = "iVBORw0KGgo" + "A" * 1400 + "=="
# A long tool result (a build log), about 120 kB, with dates only at its end: a backtracking regex engine with a
# search-wide backtrack limit stopped matching the dates there without an error (found in review of the Rust edge).
LARGE_SOURCE = "".join(f"step {i % 10} of the run: ok\n" for i in range(4500)) + "checked on 2026-11-07 at 10:00.\n" * 3
# Texts for the volatile masks (fingerprint._MASKS), each where one pattern's edge is: dates with and without a
# year, in every form the date pattern names; times and zones; ids; paths; numbers; letters and digits outside
# ASCII (Python's \w and \d are Unicode's); escaped line breaks and backslashes.
MASK_CORPUS = [
    "2026-11-09", "2026/11/09 10:00", "09/11/2026", "11-09-2026T23:59:59Z", "Sun Nov  9 04:10:00 UTC 2026",
    "Nov 9, 2026", "09 Nov 2026", "9. November 2026", "November 12", "Oct 31st", "12 November", "nov 12",
    "12 nov", "Marker 10 2026", "Monitor 12", "Rule 1 may be skipped", "max 5 mar", "top 40 Aug",
    "Mon, 09 Nov 2026 10:00:00 +0000", "Tuesday Dec 1 2026", "Dec 1st, 2026 at 9:15 AM PST",
    "2026-12-11 09:15:02.123456+05:30", "at 10:00", "10:00:00.5 PM", "23:59 GMT", "1:2", "12:345",
    "7f3a9c21-1b2d-4e5f-8a9b-0c1d2e3f4a5b", "7F3A9C21-1B2D-4E5F-8A9B-0C1D2E3F4A5B", "deadbeefdeadbeef",
    "deadbeefdeadbee", "sha 0123456789abcdef0123", "session-42 abc123 build_2026b alice42 x9",
    "/home/dev/app", "~/src/x.py", "see /etc/passwd now", "https://example.com/a/b/c", "C:\\Users\\dev\\x.txt",
    "a/b/c relative", "3.11.12", "192.168.1.10", "3.5 and 42 and 007", "-12 +7 1e10 0x1F",
    "\u0663\u0664 Arabic-Indic digits", "\uff11\uff12 fullwidth", "\u0915\u093f9 Devanagari mark",
    "e\u0301t\u00e92026", "\u2160 roman numeral 5", "\u00b2 superscript", "line\nnext 42\n/home/a/b",
    "tab\t2026-01-01", "back\\\\nslash 5", "literal \\n42", "crlf\r\n10:00", "\u3000\u2028 spaces 12",
    "data:image/png;base64," + "Q" * 1100, "inline " + "Q" * 1100 + " 12", "emoji \U0001F600 7",
    "Thu Nov 26 09:15:02 2026", "15:04:05 CET", "1st 2nd 3rd 4th", "Q3 2026", "v1.2.3-rc.4", "",
]


def usage(inp=12, read=0, write=0, out=40, split=None, **extra):
    u = {"input_tokens": inp, "cache_creation_input_tokens": write, "cache_read_input_tokens": read,
         "output_tokens": out}
    if split is not None:
        u["cache_creation"] = split
    return {**u, **extra}


def anthropic_payload(msg_id="msg_01", model="claude-sonnet-5-5", **kw):
    return {"id": msg_id, "type": "message", "role": "assistant", "model": model,
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "usage": usage(**kw)}


def chat_payload(prompt=2000, cached=0, out=30, rid="chatcmpl-1", model="gpt-5.5"):
    return {"id": rid, "object": "chat.completion", "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": out, "total_tokens": prompt + out,
                      "prompt_tokens_details": {"cached_tokens": cached}}}


def responses_payload(rid="resp_1", inp=2000, cached=0, out=30, model="gpt-5.5"):
    return {"id": rid, "object": "response", "model": model, "output": [],
            "usage": {"input_tokens": inp, "input_tokens_details": {"cached_tokens": cached},
                      "output_tokens": out, "total_tokens": inp + out}}


def sse(events, done=False):
    """A stream's lines as a server sends them: each event a `data:` line and a blank one."""
    lines = [line for e in events for line in (f"data: {json.dumps(e)}\n", "\n")]
    return lines + (["data: [DONE]\n", "\n"] if done else [])


def anthropic(name, about, body, payload=None, headers=None, status=200, **kw):
    body = {"model": "claude-sonnet-5-5", "max_tokens": 1024, **body}
    return {"name": name, "about": about, "provider": "anthropic", "api": "chat", "body": body,
            "headers": headers if headers is not None else HEADERS, "status": status,
            "payload": payload if payload is not None or "stream" in kw else anthropic_payload(write=2000), **kw}


def openai(name, about, body, payload=None, api="chat", headers=None, status=200, **kw):
    body = {"model": "gpt-5.5", **body}
    default = chat_payload() if api == "chat" else responses_payload()
    return {"name": name, "about": about, "provider": "openai", "api": api, "body": body,
            "headers": headers if headers is not None else OPENAI_HEADERS, "status": status,
            "payload": payload if payload is not None or "stream" in kw else default, **kw}


def _sorted_key_turns():
    # As tests/test_proxy.py builds them (#313): a gateway that writes sorted keys.
    system = [{"cache_control": CC, "text": "You are helpful. " * 200, "type": "text"}]
    t1 = {"max_tokens": 8, "messages": [{"content": [{"cache_control": CC, "text": "q1", "type": "text"}],
                                         "role": "user"}], "model": "claude-haiku-5-5", "system": system}
    t2 = {**t1, "messages": [{"content": "q1", "role": "user"},
                             {"content": [{"text": "a1", "type": "text"}], "role": "assistant"},
                             {"content": [{"cache_control": CC, "text": "q2", "type": "text"}], "role": "user"}]}
    return t1, t2


def t2_reverse() -> dict:
    # As tests/test_proxy.py builds it: the turn after a string, where the same message carries the marker.
    t1, _ = _sorted_key_turns()
    return {**t1, "messages": [{"content": "q1", "role": "user"},
                               {"content": [{"text": "a1", "type": "text"}], "role": "assistant"},
                               {"content": [{"cache_control": CC, "text": "q2", "type": "text"}], "role": "user"},
                               {"content": [{"text": "a2", "type": "text"}], "role": "assistant"},
                               {"content": [{"cache_control": CC, "text": "q3", "type": "text"}], "role": "user"}]}


def corpus() -> list[dict]:
    t1, t2 = _sorted_key_turns()
    convo = [{"role": "user", "content": "Fix the failing test."},
             {"role": "assistant", "content": [
                 {"type": "text", "text": "Reading it."},
                 {"type": "tool_use", "id": "toolu_01", "name": "read_file",
                  "input": {"path": "tests/test_a.py", "limit": None}}]},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01",
                                           "content": "def test_a():\n    assert 1 == 2\n"}]}]
    thinking = [{"role": "user", "content": "Why?"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "Let me think.", "signature": "c2lnbmF0dXJl"},
                    {"type": "text", "text": "Because."}]},
                {"role": "user", "content": "And then?"}]
    cases = [
        anthropic("anthropic_string_message", "a plain string message and a string system prompt",
                  {"system": "You are helpful.", "messages": [{"role": "user", "content": "Hello"}]}),
        anthropic("anthropic_list_text_message", "the same prompt as content blocks: one fingerprinted form",
                  {"system": [{"type": "text", "text": "You are helpful."}],
                   "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]}),
        anthropic("anthropic_sorted_key_marker_turn1", "#313: a gateway writing sorted keys, marker on the message",
                  t1, payload=anthropic_payload(model="claude-haiku-5-5", inp=10, write=2000)),
        anthropic("anthropic_sorted_key_marker_turn2", "#313: the marked message becomes a string next turn",
                  t2, payload=anthropic_payload(model="claude-haiku-5-5", inp=60, read=2000, write=40)),
        anthropic("anthropic_sorted_key_string_then_marker", "#313 the other way: a string, then the same message "
                  "as a sorted-key marker block", t2_reverse(),
                  payload=anthropic_payload(model="claude-haiku-5-5", inp=60, read=2000, write=40)),
        anthropic("anthropic_block_after_marker", "a router's instruction block after the marked block of the newest "
                  "message (Nasiko, compression on): the message carries `head:`, where its cache entry ends",
                  {**t2, "messages": t2["messages"][:-1] + [
                      {"content": [{"cache_control": CC, "text": "q2", "type": "text"},
                                   {"text": "Answer concisely.", "type": "text"}], "role": "user"}]},
                  payload=anthropic_payload(model="claude-haiku-5-5", inp=60, read=2000, write=40)),
        anthropic("anthropic_tool_result_after_marker", "a tool result marked, a text block after it, on a model "
                  "that drops thinking: `head:` on the cut message (a tool-result turn once cut)",
                  {"model": "claude-sonnet-4-5", "messages": [
                      {"role": "user", "content": "Look it up."},
                      {"role": "assistant", "content": [
                          {"type": "thinking", "thinking": "lookup", "signature": "c2ln"},
                          {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"id": "NW-1"}}]},
                      {"role": "user", "content": [
                          {"type": "tool_result", "tool_use_id": "toolu_1", "content": "shipped",
                           "cache_control": CC},
                          {"type": "text", "text": "Answer concisely."}]}]},
                  payload=anthropic_payload(model="claude-sonnet-4-5", inp=60, write=2000)),
        anthropic("anthropic_marker_then_nested_marker", "a marker inside a later block's tool result: no `head:` "
                  "(the entry ends inside that block's own content)",
                  {"messages": [{"role": "user", "content": [
                      {"type": "text", "text": "first", "cache_control": CC},
                      {"type": "tool_result", "tool_use_id": "toolu_1",
                       "content": [{"type": "text", "text": "x", "cache_control": CC}]},
                      {"type": "text", "text": "after"}]}]}),
        anthropic("anthropic_nfc", "precomposed text: the canonical hash equals the NFD case's",
                  {"system": "caf\u00e9 na\u00efve", "messages": [{"role": "user", "content": "\u00c5ngstr\u00f6m"}]}),
        anthropic("anthropic_nfd", "decomposed text: a different raw hash, the same canonical hash as the NFC case",
                  {"system": "cafe\u0301 nai\u0308ve", "messages": [{"role": "user", "content": "A\u030angstro\u0308m"}]}),
        anthropic("anthropic_moving_marker", "the marker moves to the newest message",
                  {"system": [{"type": "text", "text": LONG_SYSTEM, "cache_control": CC}],
                   "messages": [{"role": "user", "content": "q1"},
                                {"role": "assistant", "content": "a1"},
                                {"role": "user", "content": [{"type": "text", "text": "q2", "cache_control": CC}]}]}),
        anthropic("anthropic_tools", "two tools, a marker on the last one",
                  {"tools": [TOOLS[0], {**TOOLS[1], "cache_control": CC}], "system": "Use the tools.",
                   "messages": [{"role": "user", "content": "go"}]}),
        anthropic("anthropic_tools_reordered", "the same tools in the other order, keys reordered",
                  {"tools": [{"input_schema": TOOLS[1]["input_schema"], "name": "run",
                              "description": "Run a shell command."}, TOOLS[0]],
                   "system": "Use the tools.", "messages": [{"role": "user", "content": "go"}]}),
        anthropic("anthropic_schema_required_reordered", "a tool's required list in another order (a set)",
                  {"tools": [{**TOOLS[0], "input_schema": {**TOOLS[0]["input_schema"],
                                                           "required": ["limit", "path"]}}],
                   "messages": [{"role": "user", "content": "go"}]}),
        anthropic("anthropic_tool_use_and_result", "a tool call and its result (a tool_results block)",
                  {"tools": TOOLS, "system": "Agent.", "messages": convo}),
        anthropic("anthropic_tool_result_with_text", "a tool result followed by text: a message, waited on the tool",
                  {"tools": TOOLS, "messages": convo[:2] + [{"role": "user", "content": [
                      {"type": "tool_result", "tool_use_id": "toolu_01", "content": "ok"},
                      {"type": "text", "text": "<reminder>keep going</reminder>"}]}]}),
        anthropic("anthropic_thinking_kept", "thinking on a model that keeps it (Sonnet 5.5): hashed",
                  {"messages": thinking, "thinking": {"type": "enabled", "budget_tokens": 2048}}),
        anthropic("anthropic_thinking_dropped", "thinking on an older model (Sonnet 4.5): dropped before hashing",
                  {"model": "claude-sonnet-4-5", "messages": thinking,
                   "thinking": {"type": "enabled", "budget_tokens": 2048}},
                  payload=anthropic_payload(model="claude-sonnet-4-5", write=1500)),
        anthropic("anthropic_redacted_thinking", "redacted thinking on an older model",
                  {"model": "claude-opus-4-1", "messages": [
                      {"role": "user", "content": "x"},
                      {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "ZW5jcnlwdGVk"},
                                                        {"type": "text", "text": "y"}]},
                      {"role": "user", "content": "z"}]},
                  payload=anthropic_payload(model="claude-opus-4-1")),
        anthropic("anthropic_volatile_iso", "an ISO timestamp in the system prompt",
                  {"system": "Current time: 2026-12-11T09:15:02Z. Session 7f3a9c21-1b2d-4e5f-8a9b-0c1d2e3f4a5b.",
                   "messages": [{"role": "user", "content": "hi"}]}),
        anthropic("anthropic_volatile_date_cmd", "the date command's format, a path and a number",
                  {"system": [{"type": "text", "text": "Today is Thu Dec 11 09:15:02 UTC 2026.\nCWD: /home/dev/app\n"
                                                       "You have 42 credits. Build build_2026b."},
                              {"type": "text", "text": "Rules: Be concise.", "cache_control": CC}],
                   "messages": [{"role": "user", "content": "hi"}]}),
        anthropic("anthropic_volatile_formats", "dates in several formats, a hex id, a clock time",
                  {"system": "Dates: Nov 9, 2026; 09 Nov 2026; 11/09/2026; December 12; 3:04 PM PST; "
                             "commit 3f9a2b7c4d5e6f708192a3b4; version 3.11.12; host 192.168.1.10; Rule 1 may "
                             "be skipped; top 40 Aug.\n\tTab\nnewline 42\n/etc/passwd stays",
                   "messages": [{"role": "user", "content": "hi"}]}),
        anthropic("anthropic_mask_corpus", "one message per hard case for the volatile masks (each its own block)",
                  {"messages": [m for text in MASK_CORPUS for m in ({"role": "user", "content": text},
                                                                    {"role": "assistant", "content": "ok"})]
                   + [{"role": "user", "content": "end"}]}),
        anthropic("anthropic_large_tool_result", "a 120 kB tool result with dates at its end: masks on large text",
                  {"tools": TOOLS, "messages": convo[:2] + [{"role": "user", "content": [
                      {"type": "tool_result", "tool_use_id": "toolu_01", "content": LARGE_SOURCE}]}]}),
        anthropic("anthropic_image", "an image block (base64 over 1 KB: kept out of masking)",
                  {"messages": [{"role": "user", "content": [
                      {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": IMAGE}},
                      {"type": "text", "text": "What is in this image from 2026-12-11?"}]}]}),
        anthropic("anthropic_long_system_segments", "a system prompt over 2 kB: segment digests",
                  {"system": LONG_SYSTEM, "tools": [{**TOOLS[0], "description": "Read. " * 400}],
                   "messages": [{"role": "user", "content": "hi"}]}),
        anthropic("anthropic_ttl_1h", "every marker asks for 1 hour; usage splits the write",
                  {"system": [{"type": "text", "text": LONG_SYSTEM, "cache_control": CC_1H}],
                   "messages": [{"role": "user", "content": [{"type": "text", "text": "q", "cache_control": CC_1H}]}]},
                  payload=anthropic_payload(write=3000, split={"ephemeral_5m_input_tokens": 0,
                                                               "ephemeral_1h_input_tokens": 3000})),
        anthropic("anthropic_top_level_cache_control", "automatic caching: a top-level marker",
                  {"cache_control": CC, "system": "S.", "messages": [{"role": "user", "content": "a"},
                                                                     {"role": "assistant", "content": "b"},
                                                                     {"role": "user", "content": "c"}]},
                  payload=anthropic_payload(read=1800, write=200)),
        anthropic("anthropic_cache_control_in_schema", "a schema property named cache_control is content",
                  {"tools": [{"name": "cfg", "description": "Set caching.",
                              "input_schema": {"type": "object", "properties": {
                                  "cache_control": {"type": "string"}}, "required": ["cache_control"]},
                              "cache_control": CC}],
                   "messages": [{"role": "user", "content": "set it"},
                                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "cfg",
                                                                   "input": {"cache_control": "x"}}]},
                                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                                                              "content": "done", "cache_control": CC}]}]}),
        anthropic("anthropic_params", "prompt-affecting parameters are digested",
                  {"messages": [{"role": "user", "content": "q"}], "tool_choice": {"type": "auto"},
                   "output_config": {"effort": "high"}, "context_management": {"edits": []},
                   "temperature": 0.7, "stream": True}),
        anthropic("anthropic_wait_tool_declared", "the async wait tool is declared",
                  {"tools": [TOOLS[1], {"type": "wait_20261101", "name": "wait"}],
                   "messages": [{"role": "user", "content": "start the build"}]}),
        anthropic("anthropic_wait_tool_answered", "the last message answers a wait call",
                  {"tools": [TOOLS[1], {"type": "wait_20261101", "name": "wait"}],
                   "messages": [{"role": "user", "content": "start"},
                                {"role": "assistant", "content": [{"type": "tool_use", "id": "w1", "name": "wait",
                                                                   "input": {}}]},
                                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "w1",
                                                              "content": "done"}]}]}),
        anthropic("anthropic_resumption_paused_first", "#428: a resumed turn, the token sent before `messages`: "
                  "`paused:` and `cuts:` on the paused assistant message (thinking dropped from each cut on a model "
                  "that drops it), `resumption-first:` on the first block",
                  {"model": "claude-sonnet-4-5", "resumption": {"token": "rt_fixture_token"},
                   "messages": [{"role": "user", "content": "Write the migration plan."},
                                {"role": "assistant", "content": [
                                    {"type": "thinking", "thinking": "Plan it in parts.", "signature": "sig"},
                                    {"type": "text", "text": "Part one: the schema."},
                                    {"type": "text", "text": "Part two: the backfill."}]}]}),
        anthropic("anthropic_resumption_enabled", "#428: resumption enabled, no token, after `messages`: `cuts:` "
                  "on the newest assistant message only, cut after each of its last 8 blocks but the last",
                  {"messages": [{"role": "user", "content": "List the steps."},
                                {"role": "assistant", "content": [{"type": "text", "text": f"Step {i}."}
                                                                  for i in range(1, 11)]},
                                {"role": "user", "content": "Go on."}],
                   "resumption": {}}),
        anthropic("anthropic_resumption_paused_after", "#428: a resumed turn, the token sent after `messages`: "
                  "`paused:` and `cuts:`, no `resumption-first:`",
                  {"messages": [{"role": "user", "content": "Summarise the logs."},
                                {"role": "assistant", "content": [
                                    {"type": "text", "text": "First the errors."},
                                    {"type": "text", "text": "Then the warnings.", "cache_control": CC}]}],
                   "resumption": {"token": "rt_fixture_token"}}),
        anthropic("anthropic_server_tool", "a server tool (web search) adds a 5-minute breakpoint",
                  {"tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}],
                   "messages": [{"role": "user", "content": "search"}]}),
        anthropic("anthropic_claude_code_session", "Claude Code's session id in metadata.user_id; no session header",
                  {"metadata": {"user_id": json.dumps({"device_id": "d", "account_uuid": "a",
                                                       "session_id": "cc-session-1"})},
                   "messages": [{"role": "user", "content": "hi"}]},
                  headers={"x-api-key": "sk-ant-test-0001"}),
        anthropic("anthropic_end_user_id", "an end-user id only: the session is a user",
                  {"metadata": {"user_id": "user-123"}, "messages": [{"role": "user", "content": "hi"}]},
                  headers={"x-api-key": "sk-ant-test-0001"}),
        anthropic("anthropic_no_session", "no conversation id at all: the shared default session",
                  {"messages": [{"role": "user", "content": "hi"}]}, headers={"x-api-key": "sk-ant-test-0001"}),
        anthropic("anthropic_identity_headers", "agent, task, fork, compaction, owner, tag and Codex-style headers",
                  {"messages": [{"role": "user", "content": "hi"}]},
                  headers={"authorization": "Bearer sk-ant-test-0003", "x-prefixwise-agent-id": "planner",
                           "x-prefixwise-task-id": "task-9", "x-prefixwise-fork-of": "req-1",
                           "x-prefixwise-compaction-event": "1", "x-prefixwise-team": "search",
                           "x-prefixwise-org": "acme", "x-prefixwise-project": "bad label!",
                           "x-prefixwise-tag": "prompt-v2",
                           "thread-id": "codex-thread-1", "x-session-id": "routing-key"}),
        anthropic("anthropic_compaction_summary", "Claude Code's compaction summary opens the conversation: a "
                  "compaction, with no flag (#235)",
                  {"messages": [{"role": "user", "content": [{"type": "text", "text": CC_SUMMARY}]}]},
                  headers={"x-api-key": "sk-ant-test-0001", "x-prefixwise-session-id": "cc-1"}),
        anthropic("anthropic_x_session_id", "the client's x-session-id routing key names the session",
                  {"messages": [{"role": "user", "content": "hi"}]},
                  headers={"x-api-key": "sk-ant-test-0001", "x-session-id": "sticky-7"}),
        openai("openai_openhands_root", "OpenHands' root conversation names the session and the task (#264); the "
               "client's x-session-id comes after it",
               {"model": "gpt-5", "messages": [{"role": "user", "content": "hi"}]},
               headers={"authorization": "Bearer sk-test-0002", "x-openhands-root-session-id": "oh-root-1",
                        "x-session-id": "routing-key"}),
        anthropic("anthropic_openhands_root_task_header", "OpenHands' root conversation with Prefixwise's own task "
                  "header: the header names the task, the root the session",
                  {"messages": [{"role": "user", "content": "hi"}]},
                  headers={"x-api-key": "sk-ant-test-0001", "x-openhands-root-session-id": "oh-root-1",
                           "x-prefixwise-task-id": "task-9"}),
        anthropic("anthropic_fallback", "server-side fallback: a fallback model answered",
                  {"model": "claude-opus-5-5", "messages": [{"role": "user", "content": "hi"}]},
                  payload={**anthropic_payload(model="claude-sonnet-5-5", write=100),
                           "usage": {**usage(write=100), "iterations": [
                               {"type": "message", "model": "claude-opus-5-5", "input_tokens": 5},
                               {"type": "fallback_message", "model": "claude-sonnet-5-5", "input_tokens": 9,
                                "output_tokens": 7, "cache_read_input_tokens": 0,
                                "cache_creation_input_tokens": 1900}]}}),
        anthropic("anthropic_native_reason", "the provider's own miss reason",
                  {"tools": TOOLS, "messages": [{"role": "user", "content": "go"}]},
                  payload={**anthropic_payload(write=2000), "diagnostics": {
                      "cache_miss_reason": {"type": "tools_changed", "cache_missed_input_tokens": 1990}}}),
        anthropic("anthropic_error", "an error response: a failure record (owner tags on a carrier block)",
                  {"messages": [{"role": "user", "content": "hi"}]}, status=529,
                  payload={"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
                  headers={**HEADERS, "x-prefixwise-team": "search"}),
        anthropic("anthropic_error_no_type", "an error payload with no type: http_<status>",
                  {"system": "S.", "messages": [{"role": "user", "content": "hi"}]}, status=500, payload={}),
        anthropic("anthropic_unkeyed", "no per-install key: plain SHA-256 everywhere",
                  {"system": LONG_SYSTEM, "messages": [{"role": "user", "content": "hi"}]}, hmac_key=None),
        anthropic("anthropic_unicode", "NFD text (normalized in the canonical hash), emoji, controls, RTL",
                  {"system": "Café été \U0001F600 ‮abc   nbsp x \x07bell",
                   "messages": [{"role": "user", "content": "日本語で कि \t\r\n"}]}),
        anthropic("anthropic_numbers", "integers, floats and booleans in a tool input and usage",
                  {"messages": [{"role": "user", "content": "x"},
                                {"role": "assistant", "content": [{"type": "tool_use", "id": "n1", "name": "calc",
                                                                   "input": {"a": 1.5, "b": 1e21, "c": 1e-7,
                                                                             "d": -0.0, "e": 100.0, "f": True,
                                                                             "g": None, "h": 12345678901234567890,
                                                                             "i": 0.1, "j": 1e16,
                                                                             "k": 123456789.125}}]},
                                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "n1",
                                                              "content": [{"type": "text", "text": "2.5"}]}]}],
                   "temperature": 1.0, "top_p": 0.95},
                  latency_ms=0.1),
        anthropic("anthropic_assistant_prefill", "ends with an assistant prefill: waited on nothing",
                  {"messages": [{"role": "user", "content": "Write JSON."}, {"role": "assistant", "content": "{"}]}),
        anthropic("anthropic_empty_system_and_tools", "an empty system string and empty tool list are left out",
                  {"system": "", "tools": [], "messages": [{"role": "user", "content": "hi"}]}),
        anthropic("anthropic_document_block", "a PDF document block with a marker",
                  {"messages": [{"role": "user", "content": [
                      {"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                                      "data": "JVBERi0xLjQK" + "B" * 1100},
                       "cache_control": CC},
                      {"type": "text", "text": "Summarize."}]}]}),
        anthropic("anthropic_thread_create", "a message-thread create request: judged as a full request",
                  {"thread": {"type": "create"}, "system": "S.", "messages": [
                      {"role": "user", "content": "q1"}, {"role": "assistant", "content": [
                          {"type": "tool_use", "id": "t9", "name": "run", "input": {"z": 1, "a": 2}}]},
                      {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t9", "content": "r"}]}]}),
        anthropic("anthropic_thread_continue_unseen", "a continue request whose thread this edge never saw",
                  {"thread": {"type": "continue", "previous_message_id": "msg_prev"},
                   "messages": [{"role": "user", "content": "next"}]}),
        anthropic("anthropic_custom_edge", "an edge name of the gateway's own",
                  {"messages": [{"role": "user", "content": "hi"}]}, edge="nasiko-llm-router/0.3.1"),
        anthropic("anthropic_stream", "a streamed answer: usage from message_start and message_delta, and the time "
                  "to its first bytes",
                  {"stream": True, "messages": [{"role": "user", "content": "hi"}]}, payload=None,
                  stream=sse([{"type": "message_start", "message": {
                      "id": "msg_s1", "model": "claude-sonnet-5-5", "usage": usage(inp=5, read=1800, write=20, out=1)}},
                      {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
                      {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                       "usage": {"output_tokens": 9, "input_tokens": None}},
                      {"type": "message_stop"}]), ttft_ms=412.9),
        anthropic("anthropic_stream_cut", "a stream that ends before the model finished: upstream_dropped",
                  {"stream": True, "messages": [{"role": "user", "content": "hi"}]}, payload=None,
                  stream=sse([{"type": "message_start", "message": {"id": "msg_s2", "usage": usage()}}])[:2]),
        anthropic("anthropic_stream_error", "an error event mid-stream: a failure named by it",
                  {"stream": True, "messages": [{"role": "user", "content": "hi"}]}, payload=None,
                  stream=sse([{"type": "message_start", "message": {"id": "msg_s3", "usage": usage()}},
                              {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}])),
        anthropic("anthropic_empty_credential_header", "an empty x-api-key falls through to the next credential header",
                  {"system": "S.", "messages": [{"role": "user", "content": "hi"}]},
                  headers={"x-api-key": "", "authorization": "Bearer sk-ant-test-0004",
                           "x-prefixwise-session-id": "conformance-session"}),
        anthropic("anthropic_ttl_header_python_float", "x-prefixwise-cache-ttl as Python's float() reads it: 1_000",
                  {"messages": [{"role": "user", "content": "hi"}]},
                  headers={**HEADERS, "x-prefixwise-cache-ttl": " 1_000 "}),
        anthropic("anthropic_ttl_header_other_digits", "x-prefixwise-cache-ttl in Arabic-Indic digits (60)",
                  {"messages": [{"role": "user", "content": "hi"}]},
                  headers={**HEADERS, "x-prefixwise-cache-ttl": "\u0666\u0660"}),
        anthropic("anthropic_usage_counts_as_text", "token counts as text Python's int() reads: 1_000, Arabic-Indic 5",
                  {"messages": [{"role": "user", "content": "hi"}]},
                  payload={**anthropic_payload(), "usage": {"input_tokens": "1_000", "output_tokens": "\u0665",
                                                            "cache_read_input_tokens": " 7 ",
                                                            "cache_creation_input_tokens": 2.9}}),
        anthropic("anthropic_usage_unreadable_split", "a cache_creation that is a number: not_recorded, as in Python",
                  {"messages": [{"role": "user", "content": "hi"}]},
                  payload={**anthropic_payload(), "usage": {**usage(write=10), "cache_creation": 5}}),
        anthropic("anthropic_usage_unreadable_count", "a token count Python's int() refuses (\"1.5\"): not_recorded",
                  {"messages": [{"role": "user", "content": "hi"}]},
                  payload={**anthropic_payload(), "usage": {**usage(), "input_tokens": "1.5"}}),
        anthropic("anthropic_usage_not_an_object", "a usage that is a list: not_recorded",
                  {"messages": [{"role": "user", "content": "hi"}]},
                  payload={**anthropic_payload(), "usage": [1]}),
        anthropic("anthropic_fallback_unreadable_usage", "a fallback whose usage cannot be read: not_recorded as the fallback model's",
                  {"model": "claude-opus-5-5", "messages": [{"role": "user", "content": "hi"}]},
                  payload={**anthropic_payload(model="claude-sonnet-5-5"),
                           "usage": {**usage(), "cache_creation": "x", "iterations": [
                               {"type": "fallback_message", "model": "claude-sonnet-5-5", "input_tokens": 9}]}}),
        # -- OpenAI Chat Completions --
        openai("openai_chat_basic", "system message then user: tools before system",
               {"messages": [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hi"}]}),
        openai("openai_chat_tools", "tools, a developer message, a tool call and a tool message",
               {"tools": [{"type": "function", "function": {"name": "run", "parameters": TOOLS[1]["input_schema"]}}],
                "messages": [{"role": "developer", "content": "Be terse."},
                             {"role": "system", "content": [{"type": "text", "text": "Date 2026-12-11"}]},
                             {"role": "user", "content": "ls"},
                             {"role": "assistant", "content": None, "tool_calls": [
                                 {"id": "call_1", "type": "function",
                                  "function": {"name": "run", "arguments": "{\"cmd\": \"ls\"}"}}]},
                             {"role": "tool", "tool_call_id": "call_1", "content": "a.py"}],
                "tool_choice": "auto", "response_format": {"type": "json_object"}},
               payload=chat_payload(prompt=3000, cached=2048)),
        openai("openai_chat_cache_key", "prompt_cache_key and a mid-conversation system reminder",
               {"prompt_cache_key": "conv-42", "prompt_cache_retention": "24h",
                "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "a"},
                             {"role": "system", "content": "reminder"}, {"role": "user", "content": "b"}]}),
        openai("openai_chat_user", "an OpenAI `user` end-user id, and DeepSeek's cache fields",
               {"user": "end-user-9", "messages": [{"role": "user", "content": "hi"}]},
               headers={"authorization": "Bearer sk-test-0002"},
               payload={"id": "c2", "model": "deepseek-chat", "usage": {
                   "prompt_tokens": 1500, "completion_tokens": 3, "prompt_cache_hit_tokens": 1024,
                   "prompt_cache_miss_tokens": 476}}),
        openai("openai_chat_error", "a 429 from the provider",
               {"messages": [{"role": "user", "content": "hi"}]}, status=429,
               payload={"error": {"type": "rate_limit_exceeded", "message": "slow down"}}),
        openai("openai_chat_stream", "a streamed answer with include_usage: the usage-only last chunk",
               {"stream": True, "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "hi"}]}, payload=None,
               stream=sse([{"id": "chatcmpl-s", "model": "gpt-5.5", "choices": [{"index": 0, "delta": {"content": "h"}}]},
                           {"id": "chatcmpl-s", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                           {"id": "chatcmpl-s", "choices": [], "usage": {
                               "prompt_tokens": 1500, "completion_tokens": 2,
                               "prompt_tokens_details": {"cached_tokens": 1024}}}], done=True)),
        # -- OpenAI Responses --
        openai("openai_responses_instructions", "instructions and a string input",
               {"instructions": "You are a coding agent.", "input": "Fix it.", "reasoning": {"effort": "high"}},
               api="responses"),
        openai("openai_responses_items", "input items: a developer message, a function call and its output",
               {"tools": [{"type": "function", "name": "run", "parameters": TOOLS[1]["input_schema"]}],
                "input": [{"role": "developer", "content": "Be terse."},
                          {"role": "user", "content": [{"type": "input_text", "text": "ls"}]},
                          {"type": "function_call", "call_id": "fc_1", "name": "run", "arguments": "{}"},
                          {"type": "function_call_output", "call_id": "fc_1", "output": "a.py"}],
                "text": {"format": {"type": "text"}}},
               api="responses", payload=responses_payload(cached=1024)),
        openai("openai_responses_append_items", "cache-neutral changes: tool_choice none, a configuration_update and "
               "a developer additional_tools item (appended input; no tool_choice digest)",
               {"tools": [{"type": "function", "name": "run", "parameters": TOOLS[1]["input_schema"]}],
                "tool_choice": "none", "reasoning": {"effort": "low"},
                "input": [{"role": "user", "content": "ls"},
                          {"type": "configuration_update", "reasoning": {"effort": "high"}},
                          {"type": "additional_tools", "role": "developer", "tools": [
                              {"type": "function", "name": "grep", "parameters": TOOLS[1]["input_schema"]}]},
                          {"role": "user", "content": "now think harder"}]},
               api="responses", payload=responses_payload(cached=1024)),
        openai("openai_responses_allowed_tools", "tool_choice allowed_tools: no tool_choice digest",
               {"tools": [{"type": "function", "name": "run", "parameters": TOOLS[1]["input_schema"]}],
                "tool_choice": {"type": "allowed_tools", "mode": "auto",
                                "tools": [{"type": "function", "name": "run"}]},
                "input": "ls"}, api="responses"),
        openai("openai_responses_forced_tool", "a forced tool_choice: still a prompt-affecting parameter",
               {"tools": [{"type": "function", "name": "run", "parameters": TOOLS[1]["input_schema"]}],
                "tool_choice": {"type": "function", "name": "run"}, "input": "ls"}, api="responses"),
        openai("openai_responses_codex_summary", "Codex's compaction summary as a user message: a compaction (#235)",
               {"instructions": "You are Codex.", "input": [
                   {"role": "user", "content": [{"type": "input_text", "text": "fix the parser"}]},
                   {"role": "user", "content": [{"type": "input_text", "text": proxy_mod.CODEX_SUMMARY + "Fixed it."}]}]},
               api="responses", headers={"authorization": "Bearer sk-test-0001", "x-prefixwise-session-id": "cx-1"}),
        openai("openai_responses_remote_compaction", "a compaction item from OpenAI's server-side compaction (#235)",
               {"instructions": "You are Codex.", "input": [
                   {"type": "compaction", "encrypted_content": "gAAAAABpZ2N0"},
                   {"role": "user", "content": [{"type": "input_text", "text": "go on"}]}]},
               api="responses", headers={"authorization": "Bearer sk-test-0001", "x-prefixwise-session-id": "cx-2"}),
        openai("openai_responses_previous", "a stitched turn: previous_response_id, only the new input",
               {"previous_response_id": "resp_0", "input": [{"role": "user", "content": "and then?"}],
                "store": True}, api="responses"),
        openai("openai_responses_diagnostics", "OpenAI's own diagnostics shape",
               {"instructions": "S", "input": "x"}, api="responses",
               payload={**responses_payload(), "prompt_cache_diagnostics": {"type": "cache_miss",
                                                                            "reason": "prefix_changed"}}),
        openai("openai_responses_stream", "a streamed Responses answer: usage on response.completed",
               {"stream": True, "instructions": "S", "input": "x"}, api="responses", payload=None,
               stream=sse([{"type": "response.created", "response": {"id": "resp_s", "model": "gpt-5.5"}},
                           {"type": "response.completed", "response": {
                               "id": "resp_s", "model": "gpt-5.5", "usage": {
                                   "input_tokens": 2048, "input_tokens_details": {"cached_tokens": 1536},
                                   "output_tokens": 4}}}])),
    ]
    names = [c["name"] for c in cases]
    assert len(names) == len(set(names)), "case names must be unique"
    return cases


def seq_turn(n: int, session: str, system, *, write=2400, read=0, status=200, tools=None, message="go",
             headers=None, payload=None) -> dict:
    """Turn n of a sequence: an Anthropic request in `session` with this system prompt (a marker on it, so a write
    ends inside tools and system), and its answer."""
    body = {"model": "claude-sonnet-5-5", "max_tokens": 64, "tools": tools if tools is not None else TOOLS,
            "system": [{"type": "text", "text": system, "cache_control": CC}],
            "messages": [{"role": "user", "content": message}]}
    if payload is None:
        payload = (anthropic_payload(msg_id=f"msg_{n}", inp=10, read=read, write=write) if status < 400 else
                   {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
    return {"provider": "anthropic", "api": "chat", "body": body, "status": status, "payload": payload,
            "request_id": f"00000000-0000-4000-8000-{n:012d}",
            "headers": headers or {"x-api-key": "sk-ant-test-0001", "x-prefixwise-session-id": session}}


T = 1765432100.0
SYS = LONG_SYSTEM + "Today is 2026-12-11. Session token 7f3a9c21."
CC_SUMMARY = (proxy_mod.CLAUDE_CODE_SUMMARY + " The summary below covers the earlier portion of the conversation.\n\n"
              "Summary:\n1. Fixed the bug in the parser.")


def sequences() -> list[dict]:
    return [
        {"name": "fanout", "about": "a second session's request with the same prefix, sent while the first waits: "
                                    "fanout_age; a third, sent after the first's first byte, counts from the second",
         "turns": [seq_turn(1, "s1", SYS), seq_turn(2, "s2", SYS, write=0, read=0),
                   seq_turn(3, "s3", SYS, write=0, read=2400)],
         "events": [["send", 0, T], ["send", 1, T + 0.4], ["first_byte", 0], ["send", 2, T + 0.9],
                    ["done", 0, T + 2], ["done", 1, T + 2.5], ["done", 2, T + 3]]},
        {"name": "shared_prefix", "about": "another session's request wrote the same tools and system earlier: "
                                           "shared_age and where its write ended; the same session's is not counted",
         "turns": [seq_turn(1, "s1", SYS), seq_turn(2, "s1", SYS, write=0, read=2400, message="again"),
                   seq_turn(3, "s2", SYS, write=2400)],
         "events": [["send", 0, T], ["done", 0, T + 2], ["send", 1, T + 10], ["done", 1, T + 11],
                    ["send", 2, T + 30], ["done", 2, T + 32]]},
        {"name": "volatile_prefix", "about": "other sessions' system prompts that differ only in a date (kind date), "
                                             "an id (kind id), or both (mixed)",
         "turns": [seq_turn(1, "s1", LONG_SYSTEM + "Today is 2026-12-11. Session token 7f3a9c21."),
                   seq_turn(2, "s2", LONG_SYSTEM + "Today is 2026-12-12. Session token 7f3a9c21."),
                   seq_turn(3, "s3", LONG_SYSTEM + "Today is 2026-12-12. Session token 0b1e5d44."),
                   seq_turn(4, "s4", LONG_SYSTEM + "Today is 2026-12-13. Session token 9c8d7e66.")],
         "events": [["send", 0, T], ["done", 0, T + 2], ["send", 1, T + 20], ["done", 1, T + 22],
                    ["send", 2, T + 40], ["done", 2, T + 42], ["send", 3, T + 60], ["done", 3, T + 62]]},
        {"name": "no_write_no_share", "about": "a request that wrote nothing leaves no shared write for the next "
                                               "session; a prefix seen is kept with whether it wrote",
         "turns": [seq_turn(1, "s1", SYS, write=0), seq_turn(2, "s2", SYS),
                   seq_turn(3, "s3", LONG_SYSTEM + "Today is 2026-12-12. Session token 7f3a9c21.")],
         "events": [["send", 0, T], ["done", 0, T + 2], ["send", 1, T + 5], ["done", 1, T + 7],
                    ["send", 2, T + 9], ["done", 2, T + 11]]},
        {"name": "failure_and_stale", "about": "a failed request leaves the in-flight set and records nothing "
                                               "shared; one never answered is forgotten after 60 s",
         "turns": [seq_turn(1, "s1", SYS, status=529), seq_turn(2, "s2", SYS), seq_turn(3, "s3", SYS),
                   seq_turn(4, "s4", SYS)],
         "events": [["send", 0, T], ["done", 0, T + 1], ["send", 1, T + 2], ["send", 2, T + 63],
                    ["done", 2, T + 64], ["send", 3, T + 65], ["done", 3, T + 66], ["done", 1, T + 70]]},
        {"name": "compaction_once", "about": "a compaction summary is a compaction on the first request that carries "
                                             "it, not on the next one of its session, which carries it too; "
                                             "another session's first is its own (#235)",
         "turns": [seq_turn(1, "s1", SYS, message=CC_SUMMARY), seq_turn(2, "s1", SYS, read=2400, message=CC_SUMMARY),
                   seq_turn(3, "s2", SYS, message=CC_SUMMARY)],
         "events": [["send", 0, T], ["done", 0, T + 2], ["send", 1, T + 10], ["done", 1, T + 11],
                    ["send", 2, T + 20], ["done", 2, T + 21]]},
        {"name": "compaction_retried", "about": "the compaction request fails (529) and the client sends it again: "
                                                 "the failed one's summary is forgotten, so the retry is the "
                                                 "compaction, not a history edit; the next request is not (#235)",
         "turns": [seq_turn(1, "s1", SYS, status=529, message=CC_SUMMARY), seq_turn(2, "s1", SYS, message=CC_SUMMARY),
                   seq_turn(3, "s1", SYS, read=2400, message=CC_SUMMARY)],
         "events": [["send", 0, T], ["done", 0, T + 1], ["send", 1, T + 3], ["done", 1, T + 5],
                    ["send", 2, T + 10], ["done", 2, T + 11]]},
        {"name": "compaction_retried_in_flight", "about": "the client times out and sends the compaction request "
                                                          "again while the first is still in flight; the first then "
                                                          "fails (529): the retry, judged before that failure, is "
                                                          "the compaction too, not a history edit; the next request "
                                                          "is not (#235)",
         "turns": [seq_turn(1, "s1", SYS, status=529, message=CC_SUMMARY), seq_turn(2, "s1", SYS, message=CC_SUMMARY),
                   seq_turn(3, "s1", SYS, read=2400, message=CC_SUMMARY)],
         "events": [["send", 0, T], ["send", 1, T + 30], ["done", 0, T + 31], ["done", 1, T + 33],
                    ["send", 2, T + 40], ["done", 2, T + 41]]},
        {"name": "compaction_unrecorded", "about": "the compaction request is answered (200) but its answer cannot be "
                                                   "read (not_recorded): no failure upstream, so its summary stays "
                                                   "seen and the next request is no compaction (#235)",
         "turns": [seq_turn(1, "s1", SYS, message=CC_SUMMARY, payload=["not", "an", "object"]),
                   seq_turn(2, "s1", SYS, read=2400, message=CC_SUMMARY)],
         "events": [["send", 0, T], ["done", 0, T + 2], ["send", 1, T + 10], ["done", 1, T + 11]]},
        {"name": "after_the_fact", "about": "calls recorded only when they end, as prefixwise.wrap and the LiteLLM "
                                            "callback record them: judged at their end, timed from their send; "
                                            "the second overlaps the first and is not a fanout",
         "turns": [seq_turn(1, "s1", SYS), seq_turn(2, "s2", SYS, read=2400, write=0),
                   seq_turn(3, "s3", LONG_SYSTEM + "Today is 2026-12-14. Session token 7f3a9c21."),
                   seq_turn(4, "s4", SYS)],
         "events": [["record", 0, T, T + 3], ["record", 1, T + 1, T + 4.5], ["record", 2, T + 40, T + 47],
                    ["record", 3, T + 45, T + 46]]},
    ]


def build() -> dict[str, str]:
    saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("PREFIXWISE_")}  # (key, collector...)
    try:
        files = {f"cases/{c['name']}.json": render(fixture(c)) for c in corpus()}
        files.update({f"sequences/{c['name']}.json": render(sequence_fixture(c)) for c in sequences()})
        return files
    finally:
        os.environ.update(saved)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the files; exit 1 on any difference")
    ap.add_argument("--out", type=Path, default=OUT, help=f"the fixtures directory (default {OUT.relative_to(ROOT)})")
    args = ap.parse_args(argv)
    files = build()
    if args.check:
        present = {p.relative_to(args.out).as_posix() for d in ("cases", "sequences")
                   for p in (args.out / d).glob("*.json")}
        stale = sorted(n for n in files if not (args.out / n).is_file()
                       or (args.out / n).read_text(encoding="utf-8") != files[n])
        extra = sorted(present - set(files))
        for name in stale:
            print(f"differs or missing: {name}")
        for name in extra:
            print(f"not generated (remove it): {name}")
        if stale or extra:
            print("the edge's fixtures are out of date: run `python tools/edge_fixtures.py` and commit the result")
            return 1
        print(f"{len(files)} edge fixtures up to date")
        return 0
    for d in ("cases", "sequences"):
        (args.out / d).mkdir(parents=True, exist_ok=True)
        for old in (args.out / d).glob("*.json"):
            if f"{d}/{old.name}" not in files:
                old.unlink()
    for name, text in files.items():
        (args.out / name).write_text(text, encoding="utf-8")
    print(f"wrote {len(files)} fixtures to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
