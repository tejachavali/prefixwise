"""Anthropic Resumable Messages (#428): one assistant turn over several requests.

A response that stops at `max_tokens`, at the server timeout or with `pause_turn` can return a resumption token; the
client sends the turn's complete blocks back in one assistant message at the end of `messages`, with the token, and
"To resume again, add the new blocks to the same `assistant` message" (Resumable Messages, read 2026-12-28). The
turn's later responses are added to that message, and the next user turn sends it whole. Prefixwise compared whole
messages, so the grown message read as rewritten: `history_edit` whenever the cache did not serve everything. The
bodies here are in the documented shape (beta `resumption-2026-10-08`; `"resumption": {"type": "enabled",
"token": ...}`), built by hand: no live request was made. Seams: the proxy with a scripted upstream, the turn record
on the wire into the collector, and `explain`."""

import copy
import json

import pytest

from prefixwise.records import CUTS_TAG, PAUSED_TAG, RESUMPTION_FIRST_TAG, RecordError, TurnRecord
from test_classifier_verdicts import claude, scripted, shift

MODEL = "claude-opus-5-6"
SYSTEM = [{"type": "text", "text": "You write long technical guides. " * 150, "cache_control": {"type": "ephemeral"}}]
ASK = {"role": "user", "content": "Write a 30,000-word guide to SQL indexes."}
THINKING = {"type": "thinking", "thinking": "", "signature": "EqQBCgIYAhIM..."}
TEXT = {"type": "text", "text": "An index speeds up lookups. " * 40}
MORE_TEXT = {"type": "text", "text": "A composite index serves its leftmost columns. " * 40}
NEXT = {"role": "user", "content": "Thanks. Now a one-page summary."}
TOKEN = "Er0BCkYIBxgC-secret-token"
S = {"x-prefixwise-session-id": "guide"}


def body(messages, token=None, first=False):
    """A request that enables resumption, with `resumption` after `messages` (or before it, `first`)."""
    resumption = {"type": "enabled", **({"token": token} if token else {})}
    head = {"model": MODEL, "max_tokens": 32768, "system": copy.deepcopy(SYSTEM)}
    if first:
        return {**head, "resumption": resumption, "messages": copy.deepcopy(messages)}
    return {**head, "messages": copy.deepcopy(messages), "resumption": resumption}


def paused(*blocks):
    return {"role": "assistant", "content": list(blocks)}


FIRST = body([ASK])  # pauses after its thinking block, inside the text
RESUME = body([ASK, paused(THINKING)], TOKEN)  # the thinking block sent back with the token
AFTER = body([ASK, paused(THINKING, TEXT), NEXT])  # the turn ended; the next user turn


def run(usages, bodies):
    p = scripted(usages)
    return p, [p.handle("anthropic", b, S)[1] for b in bodies]


# -- the turn after a resumed one ---------------------------------------------------------------------------------

def test_the_next_turn_that_reads_everything_notes_no_history_edit():
    _, (_, _, e) = run([claude(write=1500), claude(read=1500, write=60), claude(read=1560, write=900)],
                       [FIRST, RESUME, AFTER])
    assert (e.cause, e.secondary_causes) == ("none", None)


def test_the_next_turn_that_reads_only_the_paused_part_is_not_a_client_edit():
    """The issue's last row: the read stopped where the resuming request wrote (the paused part). That is a
    prefix of this turn's message, so the prompt was kept; it was history_edit, legit 0."""
    _, (_, _, e) = run([claude(write=1500), claude(read=1500, write=60), claude(read=1500, write=960)],
                       [FIRST, RESUME, AFTER])
    assert e.cause != "history_edit" and e.legit is not False
    assert "history_edit" not in (e.secondary_causes or "")


def test_the_next_turn_that_reads_nothing_is_judged_as_a_kept_prompt_that_missed():
    _, (_, _, e) = run([claude(write=1500), claude(read=1500, write=60), claude(read=0, write=2400)],
                       [FIRST, RESUME, AFTER])
    assert e.cause == "routing_miss" and "history_edit" not in (e.secondary_causes or "")


def test_a_real_edit_of_the_paused_part_is_still_a_history_edit():
    edited = body([ASK, paused({**THINKING, "signature": "another"}, TEXT), NEXT])
    _, (_, _, e) = run([claude(write=1500), claude(read=1500, write=60), claude(read=0, write=2400)],
                       [FIRST, RESUME, edited])
    assert e.cause == "history_edit" and e.legit is False


def test_a_message_grown_without_a_token_on_the_previous_request_is_still_an_edit():
    """Only a request that sent a token paused its turn: the same growth after an ordinary request is a client
    rewriting an earlier answer."""
    ordinary = body([ASK, paused(THINKING)])
    _, (_, _, e) = run([claude(write=1500), claude(read=1500, write=60), claude(read=0, write=2400)],
                       [FIRST, ordinary, AFTER])
    assert e.cause == "history_edit"


def test_a_turn_that_pauses_twice_grows_the_same_message_again():
    again = body([ASK, paused(THINKING, TEXT)], TOKEN + "2")
    done = body([ASK, paused(THINKING, TEXT, MORE_TEXT), NEXT])
    _, entries = run([claude(write=1500), claude(read=1500, write=60), claude(read=0, write=1560),
                      claude(read=1560, write=900)], [FIRST, RESUME, again, done])
    assert [e.cause for e in entries[2:]] == ["routing_miss", "none"]
    assert all("history_edit" not in (e.secondary_causes or "") for e in entries)


def test_more_blocks_than_the_cuts_cover_read_as_an_edit_as_before():
    from prefixwise.fingerprint import RESUME_CUTS
    many = [{"type": "text", "text": f"Part {i}. " * 20} for i in range(RESUME_CUTS + 1)]
    _, (_, _, e) = run([claude(write=1500), claude(read=1500, write=60), claude(read=0, write=2400)],
                       [FIRST, RESUME, body([ASK, paused(THINKING, *many), NEXT])])
    assert e.cause == "history_edit"


# -- the resuming request ------------------------------------------------------------------------------------------

def test_a_resuming_request_after_a_long_response_reads_as_the_cache_expiring():
    """"A 5-minute cache can expire during a long response, and the resuming request then writes the prompt to the
    cache again" (Resumable Messages pricing). The entry's age counts from when the paused request was sent."""
    p = scripted([claude(write=1500), claude(read=0, write=1560)])
    p.handle("anthropic", FIRST, S)
    shift(p, "guide", sent=900, done=2)  # sent 15 minutes ago, answered (paused) 2 seconds ago
    e = p.handle("anthropic", RESUME, S)[1]
    assert e.cause == "ttl_expired"


# -- on the wire ---------------------------------------------------------------------------------------------------

class _Wire:
    """The proxy's collector, fed each record through its wire form, as a remote edge sends it. `strip`: tags
    removed first (an edge that does not send them). `vertex`: the location every record names."""
    remote = False

    def __init__(self, inner, strip=(), vertex=None):
        self.inner, self.strip, self.vertex, self.sent = inner, strip, vertex, []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def ingest(self, rec):
        wire = json.loads(json.dumps(rec.to_dict()))
        for b in wire["blocks"]:
            b["volatile"] = [k for k in b["volatile"] if not k.startswith(self.strip or ("\0",))]
        if self.vertex:
            wire["vertex_location"] = self.vertex
        self.sent.append(wire)
        return self.inner.ingest(TurnRecord.from_dict(wire))


def wired(usages, bodies, **kw):
    p = scripted(usages)
    p.collector = wire = _Wire(p.collector, **kw)
    return wire, [p.handle("anthropic", b, S)[1] for b in bodies]


USAGES = [claude(write=1500), claude(read=1500, write=60), claude(read=1500, write=960)]


def test_the_record_carries_the_paused_message_and_the_cuts_but_never_the_token():
    wire, (_, _, e) = wired(USAGES, [FIRST, RESUME, AFTER])
    assert e.cause != "history_edit"
    resume, after = wire.sent[1], wire.sent[2]
    assert [b["index"] for b in resume["blocks"] if PAUSED_TAG in b["volatile"]] == [len(resume["blocks"]) - 1]
    cuts = [k for b in after["blocks"] for k in b["volatile"] if k.startswith(CUTS_TAG)]
    assert len(cuts) == 1 and len(cuts[0][len(CUTS_TAG):].split(",")) == 1  # two blocks: one cut, after the first
    for w in wire.sent:
        assert TOKEN not in json.dumps(w)
        assert all("paused" not in b and "cuts" not in b for b in w["blocks"])  # (in `volatile` only)


def test_a_record_without_the_tags_reads_as_before():
    """As an edge up to 0.19.0 (or the Rust edge, which does not send them yet) sends it."""
    _, (_, _, e) = wired(USAGES, [FIRST, RESUME, AFTER], strip=(PAUSED_TAG, CUTS_TAG))
    assert e.cause == "history_edit"


def test_malformed_or_misplaced_tags_are_refused():
    wire, _ = wired(USAGES, [FIRST, RESUME, AFTER])
    after = wire.sent[2]
    at = next(i for i, b in enumerate(after["blocks"]) if any(k.startswith(CUTS_TAG) for k in b["volatile"]))
    system = next(i for i, b in enumerate(after["blocks"]) if b["role"] == "system")
    for where, bad in ((at, [CUTS_TAG + "xyz"]), (at, [CUTS_TAG + ",".join(["a" * 64] * 9)]),
                       (at, [PAUSED_TAG + "yes"]), (system, [PAUSED_TAG]), (system, [CUTS_TAG + "a" * 64]),
                       (at, [RESUMPTION_FIRST_TAG])):
        broken = json.loads(json.dumps(after))
        broken["blocks"][where]["volatile"] = [k for k in broken["blocks"][where]["volatile"]
                                               if not k.startswith(CUTS_TAG)] + bad
        with pytest.raises(RecordError):
            TurnRecord.from_dict(broken)
    keyed = json.loads(json.dumps(after))
    keyed["blocks"][at]["cuts"] = "a" * 64  # (a key of its own: only ever in `volatile`)
    with pytest.raises(RecordError):
        TurnRecord.from_dict(keyed)
    keyed = json.loads(json.dumps(after))
    keyed["facts"]["resumption_first"] = True
    with pytest.raises(RecordError):
        TurnRecord.from_dict(keyed)


# -- Claude on Google Cloud: `resumption` before `messages` --------------------------------------------------------

MISSED = [claude(write=1500), claude(read=0, write=1560)]


def test_on_google_cloud_a_resuming_request_with_resumption_first_that_missed_is_named():
    from prefixwise.findings import findings, render
    wire, (_, e) = wired(MISSED, [FIRST, body([ASK, paused(THINKING)], TOKEN, first=True)], vertex="us-east5")
    assert (e.cause, e.detail) == ("routing_miss", "resumption_before_messages")
    assert RESUMPTION_FIRST_TAG in wire.sent[1]["blocks"][0]["volatile"]
    text = render(findings(wire.inner.ledger))
    assert "put `resumption` before `messages`" in text
    assert "put `resumption` after `messages` in every request body" in text


@pytest.mark.parametrize("first, vertex, usage", [
    (False, "us-east5", claude(read=0, write=1560)),  # after `messages`, as the docs ask
    (True, None, claude(read=0, write=1560)),  # the Claude API: the docs give the rule for Google Cloud only
    (True, "us-east5", claude(read=1500, write=60)),  # it read the cache
])
def test_resumption_before_messages_false_positives(first, vertex, usage):
    _, (_, e) = wired([claude(write=1500), usage], [FIRST, body([ASK, paused(THINKING)], TOKEN, first=first)],
                      vertex=vertex)
    assert e.detail is None


def test_the_order_is_read_only_from_a_request_that_sends_a_token():
    from prefixwise.details import body_facts
    assert body_facts("anthropic", body([ASK, paused(THINKING)], TOKEN, first=True)).resumption_first
    assert not body_facts("anthropic", body([ASK, paused(THINKING)], TOKEN)).resumption_first
    assert not body_facts("anthropic", body([ASK], first=True)).resumption_first  # the first request: no token


# -- explain -------------------------------------------------------------------------------------------------------

def test_explain_pair_after_a_resumed_turn():
    from prefixwise.explain import Turn, explain_pair
    resume = Turn(body=RESUME, usage=claude(read=1500, write=60), gap_seconds=5)
    after = Turn(body=AFTER, usage=claude(read=1500, write=960), gap_seconds=5)
    assert explain_pair(resume, after, "anthropic").cause != "history_edit"
    edited = Turn(body=body([ASK, paused({**THINKING, "signature": "another"}, TEXT), NEXT]),
                  usage=claude(read=0, write=2400), gap_seconds=5)
    assert explain_pair(resume, edited, "anthropic").cause == "history_edit"
