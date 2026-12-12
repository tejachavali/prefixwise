"""A cache entry ends at the breakpoint: blocks after the previous turn's last cache marker, inside its message,
were never cached, so the next turn may drop or change them and still read the entry.

Found 2026-12-11 running Nasiko's LLM Router (compression on) in front of Prefixwise: the router appends a
second text block to the newest user message, after the block carrying the moving `cache_control` marker, and
the next turn sends that message back without it (a string, or a single text block) with the marker on a newer
message. On Anthropic (Claude Haiku 5.5, 2026-12-11) the cache held: the next turn read 4,431 of 4,616 prompt
tokens. Prefixwise compared whole messages, so its stand-in provider served nothing and the classifier said
history_edit. No compress-on body was captured (the captured run, prefixwise-experiments branch nasiko-demo-kit,
nasiko-demo/fixtures/mock-through-nasiko-2026-12-11, is compress off), so the bodies here are built by hand: the
router's sorted keys and the message shape quoted in the report, verbatim in its keys and block order:
{"role":"user","content":[{"cache_control":{"type":"ephemeral"},"text":"...","type":"text"},
{"text":"Answer concisely. Lead with ...","type":"text"}]}. Seams: the proxy in mock mode (`prefixwise serve` with no
upstream, `prefixwise check`), the verdict through a proxy whose upstream is scripted, and the turn record."""

import json

from prefixwise.proxy import PrefixwiseProxy
from prefixwise.records import TurnRecord
from test_classifier_verdicts import claude, scripted

CC = {"type": "ephemeral"}
MODEL = "claude-haiku-5-5"
SYSTEM = [{"cache_control": CC, "text": "You are Atlas, a support agent. Be precise. " * 120, "type": "text"}]
EXTRA = "Answer concisely. Lead with the answer, then at most two short supporting points."
QUESTIONS = ["Where is my order NW-482913? It was supposed to arrive yesterday.",
             "Great. Can you swap the tent in it for the two-person one?",
             "And can it still ship before Friday?"]
S = {"x-prefixwise-session-id": "nasiko"}


def _sorted(body):
    """As the router writes JSON: sorted keys."""
    return json.loads(json.dumps(body, sort_keys=True))


def turn(n, *, earlier="string", extra=EXTRA, edit=None):
    """The body of turn n (1-based) as the router sends it: earlier user messages as `earlier` ("string", or
    "block": one text block), the newest one marked, with the router's extra block after the marked one.
    `edit`: a replacement text for the first question, sent on this turn (a change before the breakpoint)."""
    msgs = []
    for i in range(n):
        text = edit if (edit is not None and i == 0) else QUESTIONS[i]
        if i == n - 1:
            content = [{"cache_control": CC, "text": text, "type": "text"}]
            if extra is not None:
                content.append({"text": extra, "type": "text"})
        else:
            content = text if earlier == "string" else [{"text": text, "type": "text"}]
        msgs.append({"role": "user", "content": content})
        if i < n - 1:
            msgs.append({"role": "assistant", "content": [{"text": f"Answer {i + 1}.", "type": "text"}]})
    return _sorted({"model": MODEL, "max_tokens": 512, "system": SYSTEM, "messages": msgs})


def mock():
    return PrefixwiseProxy(mock=True, hmac_key=b"", engine="", kv_events="", fixes=(), otel="", collector_url="",
                           azure_deployments="")


def read_of(result):
    return result["response"]["usage"]["cache_read_input_tokens"]


# -- the stand-in provider ----------------------------------------------------------------------------------------

def test_the_mock_serves_the_turns_after_the_router_drops_its_extra_block():
    p = mock()
    reads = [read_of(p.handle("anthropic", turn(n), S)[0]) for n in (1, 2, 3)]
    assert reads == [0, 2000, 2000]


def test_the_mock_serves_them_when_the_message_comes_back_as_one_text_block():
    p = mock()
    reads = [read_of(p.handle("anthropic", turn(n, earlier="block"), S)[0]) for n in (1, 2, 3)]
    assert reads == [0, 2000, 2000]


def test_a_change_before_the_breakpoint_is_still_a_miss():
    p = mock()
    p.handle("anthropic", turn(1), S)
    p.handle("anthropic", turn(2), S)
    result, entry = p.handle("anthropic", turn(3, edit="Where is my order NW-482914?"), S)
    assert read_of(result) == 0
    assert entry.cause == "history_edit"


def test_the_extra_block_kept_as_it_was_still_reads_as_today():
    p = mock()
    p.handle("anthropic", turn(1), S)
    body = turn(2)
    body["messages"][0] = turn(1)["messages"][0]  # the first message sent back whole, marker and all
    body["messages"][0]["content"][0].pop("cache_control")
    assert read_of(p.handle("anthropic", _sorted(body), S)[0]) == 2000


def test_the_marked_message_sent_again_with_another_extra_block_still_reads():
    """The marker stays on the same block (a retry) and the router appends a different instruction after it."""
    p = mock()
    p.handle("anthropic", turn(1), S)
    assert read_of(p.handle("anthropic", turn(1, extra="Answer in one sentence."), S)[0]) == 2000


def test_a_tool_result_turn_with_an_extra_block_after_its_marker():
    """The router appends to the newest user message whatever it holds: here a tool result."""
    tool_use = {"content": [{"id": "toolu_1", "input": {"id": "NW-482913"}, "name": "lookup_order",
                             "type": "tool_use"}], "role": "assistant"}
    result = {"content": "shipped", "tool_use_id": "toolu_1", "type": "tool_result"}
    first = _sorted({"model": MODEL, "max_tokens": 512, "system": SYSTEM, "messages": [
        {"role": "user", "content": QUESTIONS[0]}, tool_use,
        {"role": "user", "content": [{**result, "cache_control": CC}, {"text": EXTRA, "type": "text"}]}]})
    second = _sorted({"model": MODEL, "max_tokens": 512, "system": SYSTEM, "messages": [
        {"role": "user", "content": QUESTIONS[0]}, tool_use, {"role": "user", "content": [result]},
        {"role": "assistant", "content": [{"text": "It shipped.", "type": "text"}]},
        {"role": "user", "content": [{"cache_control": CC, "text": QUESTIONS[1], "type": "text"},
                                     {"text": EXTRA, "type": "text"}]}]})
    p = mock()
    p.handle("anthropic", first, S)
    result2, entry = p.handle("anthropic", second, S)
    assert read_of(result2) == 2000
    assert entry.cause == "none"


# -- the verdict ----------------------------------------------------------------------------------------------------

def test_the_verdict_is_a_hit_not_a_history_edit():
    """As Anthropic answered (2026-12-11): the turn after the extra block was dropped read most of its prompt."""
    p = scripted([claude(write=4300, fresh=100), claude(read=4431, write=150, fresh=35),
                  claude(read=4581, write=150, fresh=35)])
    entries = [p.handle("anthropic", turn(n), S)[1] for n in (1, 2, 3)]
    assert [e.cause for e in entries] == ["first_write", "none", "none"]
    assert [e.secondary_causes for e in entries[1:]] == [None, None]  # no history edit noted beside it either


def test_the_verdict_for_a_change_before_the_breakpoint_is_still_a_history_edit():
    p = scripted([claude(write=4300, fresh=100), claude(read=4431, write=150, fresh=35),
                  claude(read=0, write=4700, fresh=35)])
    p.handle("anthropic", turn(1), S)
    p.handle("anthropic", turn(2), S)
    entry = p.handle("anthropic", turn(3, edit="Where is my order NW-482914?"), S)[1]
    assert entry.cause == "history_edit"


# -- the record ----------------------------------------------------------------------------------------------------

class _Keeper:
    remote = False

    def __init__(self, inner):
        self.inner, self.records = inner, []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def ingest(self, rec):
        self.records.append(rec)
        return self.inner.ingest(rec)


def test_the_record_carries_where_the_cache_entry_ends_and_reads_back():
    p = mock()
    p.collector = keeper = _Keeper(p.collector)
    p.handle("anthropic", turn(1), S)
    rec = keeper.records[0]
    marked = [b for b in rec.blocks if b.head]
    assert len(marked) == 1 and marked[0].role == "messages"  # the one message cut at its marker
    wire = rec.to_dict()
    assert "head" not in wire["blocks"][marked[0].index]  # (in `volatile`: an older collector still reads it)
    back = TurnRecord.from_dict(json.loads(json.dumps(wire)))
    assert [b.head for b in back.blocks] == [b.head for b in rec.blocks]


def test_no_cut_when_the_marker_is_on_the_message_s_last_block():
    p = mock()
    p.collector = keeper = _Keeper(p.collector)
    p.handle("anthropic", turn(1, extra=None), S)
    assert not any(b.head for b in keeper.records[0].blocks)


def test_a_conversation_whose_opening_message_was_cut_is_still_found_among_others():
    """Nasiko's first turn: the opening message itself carries the extra block. Its second turn, after another
    conversation of the session came in between (a subagent on the same system prompt), is compared with its
    own first turn: the opening message, cut where the cache entry ended, still names the conversation."""
    p = scripted([claude(write=4300, fresh=100), claude(write=4400, fresh=40), claude(read=4431, write=150, fresh=35)])
    other = _sorted({"model": MODEL, "max_tokens": 512, "system": SYSTEM, "messages": [
        {"role": "user", "content": "Summarise the returns policy."},
        {"role": "assistant", "content": [{"text": "Sixty days.", "type": "text"}]},
        {"role": "user", "content": [{"cache_control": CC, "text": "And for climbing gear?", "type": "text"}]}]})
    p.handle("anthropic", turn(1), S)
    p.handle("anthropic", other, S)
    entry = p.handle("anthropic", turn(2), S)[1]
    assert (entry.cause, entry.secondary_causes) == ("none", None)


def _record(extra=None):
    p = mock()
    p.collector = keeper = _Keeper(p.collector)
    p.handle("anthropic", turn(1, extra=extra) if extra is not None else turn(1), S)
    return keeper.records[0].to_dict()


def test_a_record_without_the_tag_reads_with_no_head():
    """As an edge up to 0.16.0 sends it: the message is then compared whole, as before."""
    wire = _record()
    for b in wire["blocks"]:
        b["volatile"] = [k for k in b["volatile"] if not k.startswith("head:")]
    assert not any(b.head for b in TurnRecord.from_dict(wire).blocks)


def test_a_malformed_or_misplaced_head_is_refused():
    import pytest
    from prefixwise.records import RecordError
    wire = _record()
    at = next(i for i, b in enumerate(wire["blocks"]) if any(k.startswith("head:") for k in b["volatile"]))
    for bad in (["head:xyz"], ["head:" + "a" * 64, "head:" + "b" * 64]):
        broken = json.loads(json.dumps(wire))
        broken["blocks"][at]["volatile"] = [k for k in broken["blocks"][at]["volatile"]
                                            if not k.startswith("head:")] + bad
        with pytest.raises(RecordError):
            TurnRecord.from_dict(broken)
    keyed = json.loads(json.dumps(wire))
    keyed["blocks"][at]["head"] = "a" * 64  # (a key of its own: only ever in `volatile`)
    with pytest.raises(RecordError):
        TurnRecord.from_dict(keyed)


# -- the conversation, when its opening was cut on one turn only (independent review of #327) ----------------------

DOC = {"source": {"data": "Order NW-482913: tent, two-person; shipped 2026-12-09. " * 40, "media_type": "text/plain",
                  "type": "text"}, "type": "document"}


def _doc_turns():
    """A conversation whose first turn is one message, a marked document then a question; on its second turn the
    message is sent whole (the client keeps what it sent), the marker on a newer message. Another conversation
    of the session, on the same system prompt, comes in between."""
    first = _sorted({"model": MODEL, "max_tokens": 512, "system": SYSTEM, "messages": [
        {"role": "user", "content": [{**DOC, "cache_control": CC}, {"text": QUESTIONS[0], "type": "text"}]}]})
    other = _sorted({"model": MODEL, "max_tokens": 512, "system": SYSTEM, "messages": [
        {"role": "user", "content": [{"cache_control": CC, "text": "Summarise the returns policy.", "type": "text"}]}]})
    second = _sorted({"model": MODEL, "max_tokens": 512, "system": SYSTEM, "messages": [
        {"role": "user", "content": [DOC, {"text": QUESTIONS[0], "type": "text"}]},
        {"role": "assistant", "content": [{"text": "It shipped.", "type": "text"}]},
        {"role": "user", "content": [{"cache_control": CC, "text": QUESTIONS[1], "type": "text"}]}]})
    return first, other, second


def _doc_verdict(third_usage):
    first, other, second = _doc_turns()
    p = scripted([claude(write=3000, fresh=60), claude(write=2600, fresh=40), third_usage])
    p.handle("anthropic", first, S)
    p.handle("anthropic", other, S)
    return p.handle("anthropic", second, S)[1]


def test_the_opening_sent_whole_after_being_cut_is_still_its_own_conversation_when_it_misses():
    """Turn 2 really missed the document: compared with its own first turn, never taken for a new conversation
    whose shared prefix was served."""
    entry = _doc_verdict(claude(read=600, write=3000, fresh=60))
    assert entry.cause != "none"
    assert "new conversation" not in (entry.evidence or "")


def test_the_opening_sent_whole_after_being_cut_reads_as_a_hit_with_consistent_numbers():
    entry = _doc_verdict(claude(read=3000, write=500, fresh=60))
    assert entry.cause == "none"
    assert "new conversation" not in (entry.evidence or "")
    assert entry.cached_tokens <= entry.prompt_tokens


def test_a_rewind_to_a_turn_whose_newest_message_carried_the_extra_block_is_an_earlier_point():
    """Turns 2 and 3, then turn 2 sent again (a rewind, or turn 2's record delivered late): its newest message,
    with the router's block after the marker, is turn 3's second question cut where turn 2's cache entry ended.
    It is an earlier point of the same conversation, as it is without the router."""
    for extra in (EXTRA, None):
        p = scripted([claude(write=4300, fresh=100), claude(read=4300, write=150, fresh=35),
                      claude(read=4450, write=150, fresh=35)])
        p.handle("anthropic", turn(2, extra=extra), S)
        p.handle("anthropic", turn(3, extra=extra), S)
        entry = p.handle("anthropic", turn(2, extra=extra), S)[1]
        assert "an earlier point of this conversation" in entry.evidence, (extra, entry.cause, entry.evidence)


def test_a_subagent_of_another_type_opening_with_the_cut_message_starts_a_new_conversation():
    """Re-review of #327: the cut alone does not make it the same conversation. A subagent whose system prompt
    differs opens with the message another conversation sent with the router's block: a new conversation, as on
    main; on the same system prompt (the Nasiko shape) it is still the same conversation."""
    agent = [{"cache_control": CC, "text": "You are a returns specialist. " * 120, "type": "text"}]
    for system, read, cause in ((agent, 0, "first_write"), (SYSTEM, 4300, "none")):
        p = scripted([claude(write=4300, fresh=100), claude(read=read, write=4400 - read, fresh=40)])
        p.handle("anthropic", turn(1), S)  # conversation A: [question (marked), the router's block]
        sub = _sorted({"model": MODEL, "max_tokens": 512, "system": system,
                       "messages": [{"role": "user", "content": QUESTIONS[0]}, {"role": "assistant", "content": "ok"},
                                    {"role": "user", "content": [{"cache_control": CC, "text": "go", "type": "text"}]}]})
        entry = p.handle("anthropic", sub, S)[1]
        assert entry.cause == cause, (system is SYSTEM, entry.cause, entry.evidence)
