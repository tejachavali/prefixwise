"""A cache entry ends at the breakpoint: blocks after the previous turn's last cache marker, inside its message,
were never cached, so the next turn may drop or change them and still read the entry.

Found 2026-12-11 running Nasiko's LLM Router (compression on) in front of Prefixwise: the router appends a
second text block to the newest user message, after the block carrying the moving `cache_control` marker, and
the next turn sends that message back without it (a string, or a single text block) with the marker on a newer
message. On Anthropic (Claude Haiku 5.5, 2026-12-11) the cache held: the next turn read 4,431 of 4,616 prompt
tokens. Prefixwise compared whole messages, so its stand-in provider served nothing and the classifier said
history_edit. The request bodies here are built by hand in the router's shape (sorted keys, as it writes them);
the turn shape is the one quoted in the report. Seams: the proxy in mock mode (`prefixwise serve` with no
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
