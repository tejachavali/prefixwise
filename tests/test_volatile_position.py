"""Where a volatile value sits in the system prompt, and the advice it changes (#251): nobody whose date is
already at the end is told to move it there. Verdicts and token counts do not depend on it."""

import dataclasses
import itertools
import json
import os
import random

import pytest

from prefixwise.check import VolatileWatch
from prefixwise.classifier import NEAR_END, volatile_at
from prefixwise.collector import Collector
from prefixwise.details import Facts, volatile_only
from prefixwise.fingerprint import (BlockFingerprint, Fingerprinter, canonical_bytes, first_volatile, mask_only, mask_volatiles)
from prefixwise.ledger import Ledger
from prefixwise.pricing import PriceTable
from prefixwise.proxy import PrefixwiseProxy
from prefixwise.records import FIRST_AT_TAG, RecordError, TurnRecord

RULES = "You must follow the house rules and never skip one. " * 200
NUMBERED = "".join(f"{i}. Follow house rule number {i}, always. " for i in range(1, 200))
DATES = frozenset(("date", "time"))
MOVE = "move it to the end of the prompt"
NEAR = "moving it to the end of the system prompt would not help"


def day(d):
    return f" Today is 2026-12-{d:02d}."


PLACES = {"start": lambda d, text=RULES: day(d) + text, "middle": lambda d, text=RULES: text + day(d) + text,
          "end": lambda d, text=RULES: text + day(d)}


def proxy(**kw):
    return PrefixwiseProxy(ledger_path=":memory:", mock=True, fixes=(), **{"engine": "", "kv_events": "", "otel": "",
                                                                         "collector_url": "", **kw})


SHAPES = {
    "openai": lambda s, m: {"model": "gpt-5", "messages": [{"role": "system", "content": s}, *m]},
    "anthropic": lambda s, m: {"model": "claude-sonnet-4-5", "max_tokens": 9, "messages": m, "system": s},
    "anthropic_blocks": lambda s, m: {"model": "claude-sonnet-4-5", "max_tokens": 9, "messages": m, "system": [
        {"type": "text", "text": s, "cache_control": {"type": "ephemeral"}}]},
}
U, A, V = ({"role": r, "content": c} for r, c in (("user", "hi"), ("assistant", "ok"), ("user", "more")))


def two_turns(first, second, shape="openai", cached=0, via=None, tools=None, p=None):
    """The second turn's row, after two turns whose system prompts are `first` and `second`."""
    p = p or proxy()
    provider = "openai" if shape == "openai" else "anthropic"
    for i, (system, msgs) in enumerate(((first, [U]), (second, [U, A, V]))):
        body = SHAPES[shape](system, msgs)
        if tools:
            body["tools"] = tools[i]
        ctx = p.prepare(provider, body, {"x-session-id": "s"})
        read = cached if i else 0
        if provider == "openai":
            payload = {"id": f"c{i}", "model": "gpt-5", "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                       "usage": {"prompt_tokens": 12000 + 20 * i, "completion_tokens": 5,
                                 "prompt_tokens_details": {"cached_tokens": read}}}
        else:
            payload = {"id": f"m{i}", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5",
                       "content": [], "usage": {"input_tokens": 20 * i, "output_tokens": 5, "cache_read_input_tokens": read,
                                                "cache_creation_input_tokens": 12000 - read}}
        _, entry = p.finalize(ctx, 200, payload)
    return entry


# -- the position --------------------------------------------------------------------------------

def text_of(value):
    return canonical_bytes({"role": "system", "content": value}).decode()


@pytest.mark.parametrize("place, low, high", [("start", 0, 10), ("middle", 490, 510), ("end", 990, 1000)])
def test_the_first_date_is_placed(place, low, high):
    any_, date, id_ = first_volatile(text_of(PLACES[place](3)))
    assert low <= date <= high and any_ == date and id_ == -1


def test_numbers_come_first_in_any_but_not_in_dates_or_ids():
    any_, date, id_ = first_volatile(text_of(PLACES["end"](3, NUMBERED) + " session-7f3a"))
    assert any_ < 20 and date > 950 and id_ > 950 and id_ > date


def test_text_with_nothing_volatile_has_no_position():
    assert first_volatile(text_of("Be careful. /home/me/work")) == (-1, -1, -1)  # (a path is not masked)


def test_line_breaks_in_json_text_are_boundaries():
    text = text_of("Be careful.\n" * 100 + "Thu Dec 3 09:15:02 2026")
    assert first_volatile(text)[1] > 950


def test_it_is_a_lower_bound_on_the_first_difference():
    """Whatever changed, as long as the masked texts are equal: never claimed later than it is."""
    rng = random.Random(0)
    words = ["rule", "never", "2026-12-{d:02d}", "{d}", "v{d}", "session-{d}a", "09:{d:02d}", "é", "\n", '"q"', "\\n",
             "/home/a{d}/b", "Thu Dec {d} 2026", "deadbeef{d:08d}", "<N>", "<DATE>", "<TIME>", "<ID>"]
    checked = 0
    for _ in range(3000):
        parts = rng.choices(words, k=rng.randint(1, 30))
        a, b = (text_of(" ".join(p.format(d=rng.randint(1, 28)) for p in parts)) for _ in range(2))
        if a == b or mask_volatiles(a, json_text=True) != mask_volatiles(b, json_text=True):
            continue
        checked += 1
        assert first_volatile(b)[0] >= 0
        assert first_volatile(b)[0] * len(b) <= 1000 * len(os.path.commonprefix([a, b]))
    assert checked > 500


def test_the_first_date_is_a_lower_bound_when_only_dates_changed():
    rng = random.Random(1)
    words = ["rule 7", "never", "2026-12-{d:02d}", "v2", "09:{d:02d}", "Thu Dec {d} 2026", "session-4a", "\n",
             "<DATE>", "<TIME>"]
    checked = 0
    for _ in range(2000):
        parts = rng.choices(words, k=rng.randint(1, 30))
        a, b = (text_of(" ".join(p.format(d=rng.randint(1, 28)) for p in parts)) for _ in range(2))
        if a == b or mask_only(a, DATES, json_text=True) != mask_only(b, DATES, json_text=True):
            continue
        checked += 1
        assert 0 <= first_volatile(b)[1] * len(b) <= 1000 * len(os.path.commonprefix([a, b]))
    assert checked > 500


def test_only_system_blocks_carry_it():
    fp = Fingerprinter()
    for role in ("system", "system_dynamic"):
        assert fp.fingerprint_block(role, 0, RULES + day(3)).first_at
    for role in ("tools", "user", "messages", "tool_results"):
        assert fp.fingerprint_block(role, 0, {"text": RULES + day(3)}).first_at == ""
    assert fp.fingerprint_block("system", 0, "No values here.").first_at == ""


def test_it_is_memoised(monkeypatch):
    from prefixwise import fingerprint
    calls = []
    real = fingerprint.first_volatile
    monkeypatch.setattr(fingerprint, "first_volatile", lambda *a, **kw: calls.append(1) or real(*a, **kw))
    fp = Fingerprinter()
    value = RULES + day(3)
    for role in ("user", "system", "user", "system", "system"):  # the same text in another role first
        assert bool(fp.fingerprint_block(role, 0, value).first_at) is (role == "system")
    assert len(calls) == 1


def block(at, size=1000):
    return BlockFingerprint("system", 0, "r", "c", "m", size, first_at=at)


def test_the_position_counts_the_system_blocks_before_the_one_that_changed():
    blocks = [block("", 9000), block("500,600,-1", 1000)]
    assert volatile_at(blocks, None, 1) == pytest.approx(0.95)
    assert volatile_at(blocks, "date", 1) == pytest.approx(0.96)
    assert volatile_at(blocks, "id", 1) is None and volatile_at(blocks, None, 0) is None
    assert volatile_at([], None) is None and volatile_at([block("5,5,5", 0)]) is None
    assert volatile_at([block("5,5")]) is None and volatile_at([block("x,y,z")]) is None
    assert volatile_at(blocks, None, 7) is None


# -- what alone changed --------------------------------------------------------------------------

def facts(c="c", t="t", i="i"):
    return Facts(prefix_key_canonical=c, prefix_key_masked_time=t, prefix_key_masked_id=i)


def test_what_alone_changed():
    assert volatile_only(facts("c1", "t", "i1"), facts("c2", "t", "i2")) == "date"
    assert volatile_only(facts("c1", "t1", "i"), facts("c2", "t2", "i")) == "id"
    assert volatile_only(facts("c1", "t1", "i1"), facts("c2", "t2", "i2")) is None
    assert volatile_only(facts(), facts()) is None  # nothing in these keys changed: they prove nothing
    assert volatile_only(None, facts()) is None and volatile_only(Facts(), Facts()) is None


def test_a_placeholder_written_in_the_prompt_caps_the_position():
    """"Use <N> here" masks to itself, so the other turn's "Use 7 here" is equal once masked: the
    change can be at the placeholder, before the date."""
    a, b = (text_of(f"Use {n} here. {RULES}Today 2026-12-0{d}") for n, d in (("7", 2), ("<N>", 3)))
    assert mask_volatiles(a, json_text=True) == mask_volatiles(b, json_text=True)
    reported = first_volatile(b)
    assert all(0 <= at * len(b) <= 1000 * len(os.path.commonprefix([a, b])) for at in reported[:2])
    for literal in ("<DATE>", "<TIME>", "<ID>"):
        assert first_volatile(text_of(f"A {literal} b. {RULES}Today 2026-12-02"))[1] < 10
    assert first_volatile(text_of(f"{RULES}Today 2026-12-02 <N>"))[1] > 950  # a placeholder after it: no cap


def test_two_turns_that_continue_one_response_are_compared_with_it():
    """B and C both continue A; C is compared with A, not with B, the thread's latest turn. B and C
    differ only in a late time, but A and C also differ in a counter at the start, so nothing may say
    the change is near the end."""
    p = proxy()

    def turn(rid, n, minute, prev=None):
        body = {"model": "gpt-5", "instructions": f"Turns used: {n}. {RULES}Now 10:{minute:02d}",
                "input": [{"role": "user", "content": f"go {rid}"}]}
        if prev:
            body["previous_response_id"] = prev
        ctx = p.prepare("openai", body, {"x-session-id": "s"}, api="responses")
        _, e = p.finalize(ctx, 200, {"id": rid, "object": "response", "model": "gpt-5", "output": [], "usage": {
            "input_tokens": 12000, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 5}})
        return e
    turn("resp_a", 1, 0)
    assert turn("resp_b", 2, 1, "resp_a").cause == "volatile_system"
    c = turn("resp_c", 2, 2, "resp_a")  # a regenerate: it continues A too
    assert c.cause == "volatile_system"
    assert NEAR not in c.evidence and MOVE in c.evidence


def test_several_system_blocks_with_the_value_near_the_end_of_the_last():
    """Two system messages, the date at the end of the second: the position counts the first one."""
    def two(d):
        return {"model": "gpt-5", "messages": [{"role": "system", "content": RULES},
                                               {"role": "system", "content": PLACES["end"](d)}, U]}
    p = proxy()
    for i, d in enumerate((2, 3)):
        ctx = p.prepare("openai", two(d), {"x-session-id": "s"})
        _, e = p.finalize(ctx, 200, {"id": f"c{i}", "model": "gpt-5", "usage": {
            "prompt_tokens": 12000, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 0}}})
    assert e.cause == "volatile_system" and NEAR in e.evidence and MOVE not in e.evidence


def test_on_anthropic_the_advice_names_a_block_of_its_own():
    for shape in ("anthropic", "anthropic_blocks"):
        e = two_turns(PLACES["end"](2), PLACES["end"](3), shape)
        assert NEAR in e.evidence and "system block of its own with cache_control" in e.evidence
    assert "cache_control" not in two_turns(PLACES["end"](2), PLACES["end"](3)).evidence  # OpenAI


# -- the advice under volatile_system ------------------------------------------------------------

@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("text", [RULES, NUMBERED], ids=["words", "numbered"])
def test_only_a_value_near_the_end_gets_other_advice(shape, place, text):
    e = two_turns(PLACES[place](2, text), PLACES[place](3, text), shape)
    assert e.cause == "volatile_system"
    if place == "end":
        assert NEAR in e.evidence and MOVE not in e.evidence and "set the date once per day" in e.evidence
        assert "latest user message" in e.evidence and "at least about 99% of the way into it" in e.evidence
    else:
        assert MOVE in e.evidence and NEAR not in e.evidence


def test_several_values_with_only_the_last_one_changing():
    """An early date that did not change: which date changed is not known, so the early one decides."""
    e = two_turns("Written 2026-01-01. " + PLACES["end"](2), "Written 2026-01-01. " + PLACES["end"](3))
    assert e.cause == "volatile_system" and MOVE in e.evidence and NEAR not in e.evidence


def test_an_early_id_does_not_hide_a_late_date_that_changed_alone():
    e = two_turns("You are agent-7f. " + PLACES["end"](2), "You are agent-7f. " + PLACES["end"](3))
    assert NEAR in e.evidence and "carries a date or timestamp," in e.evidence  # the date, not the id


def test_an_id_that_changed_alone_at_the_end():
    e = two_turns(NUMBERED + "Session: run-7fa1", NUMBERED + "Session: run-8bc2")
    assert e.cause == "volatile_system" and NEAR in e.evidence and "carries an id," in e.evidence
    assert "once per day" not in e.evidence


def test_a_number_that_changed_alone():
    e = two_turns(RULES + "Tokens left: 41", RULES + "Tokens left: 40")
    assert e.cause == "volatile_system" and NEAR in e.evidence and "carries numbers," in e.evidence
    e = two_turns(NUMBERED + "Tokens left: 41", NUMBERED + "Tokens left: 40")
    assert e.cause == "volatile_system" and NEAR not in e.evidence  # (which number is not known)


def test_a_date_that_changed_with_an_early_number_is_placed_by_the_number():
    a, b = f"Step 1. {RULES}{day(2)}", f"Step 2. {RULES}{day(3)}"
    e = two_turns(a, b)
    assert e.cause == "volatile_system" and MOVE in e.evidence and NEAR not in e.evidence


def test_a_json_shaped_system_prompt():
    def prompt(d):
        return json.dumps({"rules": RULES.split(". "), "now": f"2026-12-{d:02d}T09:15:02Z"}, indent=1)
    e = two_turns(prompt(2), prompt(3))
    assert e.cause == "volatile_system" and NEAR in e.evidence


def test_several_system_messages():
    """The keys that prove what alone changed cover the first system message only."""
    def body(d, n):
        return {"model": "gpt-5", "messages": [{"role": "system", "content": RULES},
                                               {"role": "system", "content": f"Left: {n}. {RULES}{day(d)}"}, U]}
    p = proxy()
    for i, (d, n) in enumerate(((2, 7), (3, 6))):
        b = body(d, n)
        b["messages"] += [A, V] if i else []
        _, e = p.finalize(p.prepare("openai", b, {"x-session-id": "s"}), 200, {
            "id": f"c{i}", "model": "gpt-5", "usage": {"prompt_tokens": 9000, "completion_tokens": 1,
                                                       "prompt_tokens_details": {"cached_tokens": 0}}})
    assert e.cause == "volatile_system" and NEAR not in e.evidence  # the number, half way in, may be the change


def test_with_several_system_messages_the_first_value_of_any_kind_decides():
    p = proxy()
    for i, d in enumerate((2, 3)):
        b = {"model": "gpt-5", "messages": [{"role": "system", "content": PLACES["end"](d, NUMBERED)},
                                            {"role": "system", "content": "Be brief."}, U, *([A, V] if i else [])]}
        _, e = p.finalize(p.prepare("openai", b, {"x-session-id": "s"}), 200, {
            "id": f"c{i}", "model": "gpt-5", "usage": {"prompt_tokens": 9000, "completion_tokens": 1,
                                                       "prompt_tokens_details": {"cached_tokens": 0}}})
    assert e.cause == "volatile_system" and NEAR not in e.evidence


def test_a_path_is_still_named():
    e = two_turns("Work in /home/me/src. " + PLACES["end"](2), "Work in /home/me/src. " + PLACES["end"](3))
    assert NEAR in e.evidence and "file path" in e.evidence


@pytest.mark.parametrize("cached", [0, 6000, 11000, 11904])
@pytest.mark.parametrize("place", PLACES)
def test_verdicts_and_tokens_do_not_depend_on_it(cached, place, monkeypatch):
    def run():  # the whole row but the advice (evidence), the ids and the timings
        e = two_turns(PLACES[place](2), PLACES[place](3), cached=cached)
        row = dataclasses.asdict(e)
        for key in ("evidence", "request_id", "latency_ms", "overhead_ms", "cache_age_seconds", "gap_seconds"):
            row.pop(key)
        return row
    with_it = run()
    monkeypatch.setattr("prefixwise.fingerprint.first_volatile", lambda *a, **kw: (-1, -1, -1))
    assert run() == with_it


# -- volatile_prefix_at_start --------------------------------------------------------------------

@pytest.mark.parametrize("place, near", [("start", False), ("middle", False), ("end", True)])
def test_the_advice_for_a_new_session(place, near):
    p = proxy()
    for i, (sid, d) in enumerate((("a", 2), ("b", 3))):
        ctx = p.prepare("openai", SHAPES["openai"](PLACES[place](d, NUMBERED), [U]), {"x-session-id": sid})
        _, e = p.finalize(ctx, 200, {"id": f"c{i}", "model": "gpt-5", "usage": {
            "prompt_tokens": 12000, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 0}}})
    assert e.cause == "first_write" and e.detail == "volatile_prefix_at_start"
    assert ("moving it to the end of the system prompt would not help" in e.evidence) is near
    assert ("to the end of the prompt" in e.evidence) is not near
    assert ("first user message" in e.evidence) is near and "once per day" in e.evidence


@pytest.mark.parametrize("text, value, once", [
    (NUMBERED, "Session: run-{d}fa1", False),  # only the id changed: the numbers before it did not
    (RULES, "Session: run-{d}fa1, 2026-12-0{d}", False),  # an id and a date ("mixed"): no early number
], ids=["id", "mixed"])
def test_the_advice_for_a_new_session_with_an_id(text, value, once):
    p = proxy()
    for i, (sid, d) in enumerate((("a", 2), ("b", 3))):
        ctx = p.prepare("openai", SHAPES["openai"](text + value.format(d=d), [U]), {"x-session-id": sid})
        _, e = p.finalize(ctx, 200, {"id": f"c{i}", "model": "gpt-5", "usage": {
            "prompt_tokens": 12000, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 0}}})
    assert e.cause == "first_write" and e.detail == "volatile_prefix_at_start"
    assert "would not help" in e.evidence and "first user message" in e.evidence
    assert ("once per day" in e.evidence) is once


# -- the wire ------------------------------------------------------------------------------------

def record(system, p=None):
    p = p or proxy()
    ctx = p.prepare("openai", SHAPES["openai"](system, [U]), {"x-session-id": "s"})
    return p._record(ctx, 200, p.fingerprinter.fingerprint_blocks([("system", system), ("user", "hi")]),
                     usage={"prompt_tokens": 12000, "prompt_tokens_details": {"cached_tokens": 0}})


def test_it_travels_in_a_field_an_older_collector_reads():
    d = json.loads(json.dumps(record(PLACES["end"](3)).to_dict()))
    assert all("first_at" not in b for b in d["blocks"])  # a 0.13.0 collector refuses a block key it does not know
    tags = [k for b in d["blocks"] for k in b["volatile"] if k.startswith(FIRST_AT_TAG)]
    assert len(tags) == 1
    back = TurnRecord.from_dict(d)
    assert back.blocks[0].first_at == tags[0][len(FIRST_AT_TAG):] and "date" in back.blocks[0].volatile
    assert not any(k.startswith(FIRST_AT_TAG) for b in back.blocks for k in b.volatile)
    assert back.to_dict() == d


def test_a_record_holds_three_numbers_and_no_text():
    d = json.dumps(record(RULES + "Today is 2026-12-03.").to_dict())
    assert "2026-12-03" not in d and "house rules" not in d


def test_a_remote_collector_gives_the_same_advice():
    """The edge computes it from the current request alone; the collector is given only the record."""
    coll = Collector(Ledger(":memory:"), PriceTable.load(""))
    for i, d in enumerate((2, 3)):
        p = proxy()  # a fresh edge each turn: it has no record of the previous one
        rec = record(PLACES["end"](d), p)
        rec.request_id = f"r{i}"
        rec.sent_at = rec.done_at = 1_796_000_000.0 + i
        _, e = coll.ingest(TurnRecord.from_dict(json.loads(json.dumps(rec.to_dict()))))
    assert e.cause == "volatile_system" and NEAR in e.evidence


def test_an_older_edges_record_gives_the_old_advice():
    coll = Collector(Ledger(":memory:"), PriceTable.load(""))
    for i, d in enumerate((2, 3)):
        rec = record(PLACES["end"](d)).to_dict()
        for b in rec["blocks"]:
            b["volatile"] = [k for k in b["volatile"] if not k.startswith(FIRST_AT_TAG)]
        rec.update(request_id=f"r{i}", sent_at=1_796_000_000.0 + i, done_at=1_796_000_000.0 + i)
        _, e = coll.ingest(TurnRecord.from_dict(rec))
    assert e.cause == "volatile_system" and MOVE in e.evidence


@pytest.mark.parametrize("bad", ["", "1,2", "1,2,3,4", "a,b,c", "1,2,-5", "99999,1,1", "1, 2,3", "1,2,3\n"])
def test_a_malformed_position_is_refused(bad):
    d = record(PLACES["end"](3)).to_dict()
    d["blocks"][0]["volatile"] = ["date", FIRST_AT_TAG + bad]
    with pytest.raises(RecordError, match="first_at"):
        TurnRecord.from_dict(d)


def test_two_positions_are_refused():
    d = record(PLACES["end"](3)).to_dict()
    d["blocks"][0]["volatile"] = [FIRST_AT_TAG + "1,2,3", FIRST_AT_TAG + "1,2,3"]
    with pytest.raises(RecordError, match="more than one first_at"):
        TurnRecord.from_dict(d)


# -- the general advice, and check ---------------------------------------------------------------

def test_the_advice_per_cause_is_true_wherever_the_value_is():
    from prefixwise.findings import DETAIL_FIX
    from prefixwise.fixes import FIX_ADVICE
    for text in (FIX_ADVICE["volatile_system"]["fix"], DETAIL_FIX["volatile_prefix_at_start"]):
        assert "end of the prompt" not in text and "user message" in text and "once per day" in text


class _Rep:
    volatile_scenarios: set = set()


@pytest.mark.parametrize("place, near", [("start", False), ("middle", False), ("end", True)])
@pytest.mark.parametrize("as_json", [False, True])
def test_check_warns_by_where_the_date_is(place, near, as_json):
    watch = VolatileWatch()
    prompt = PLACES[place](3, NUMBERED)
    watch("openai", "s", [("tools", {"x": "2026-01-01"}), ("system", {"content": prompt} if as_json else prompt)])
    warning, = watch.warnings(_Rep())
    assert ("already near the end" in warning) is near and ("Move it to the end" in warning) is not near


@pytest.mark.parametrize("order", list(itertools.permutations(["start", "end"])))
def test_check_goes_by_the_earliest_seen_in_a_scenario(order):
    watch = VolatileWatch()
    for place in order:
        watch("openai", "s", [("system", PLACES[place](3))])
    assert "Move it to the end" in watch.warnings(_Rep())[0]


def test_check_counts_the_system_blocks_together():
    watch = VolatileWatch()
    watch("openai", "s", [("system", RULES), ("system", "Now: 2026-12-03."), ("system_dynamic", "")])
    assert "already near the end" in watch.warnings(_Rep())[0]
    watch("openai", "t", [("system", "Now: 2026-12-03."), ("system", RULES)])
    assert "Move it to the end" in watch.warnings(_Rep())[1]


def test_check_with_a_path_keeps_the_general_advice():
    watch = VolatileWatch()
    watch("openai", "s", [("system", "Work in /home/me/src. " + PLACES["end"](3))])
    assert "Move it to the end" in watch.warnings(_Rep())[0]
    assert NEAR_END == 0.9
