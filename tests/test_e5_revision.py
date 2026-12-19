"""E5 revision harness: ablation switch, harder injections, capped mock, threshold patches, baseline mapping."""

import copy
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "e5_revision"))

import e5_revision as R  # noqa: E402
from prefixwise import classifier, collector  # noqa: E402


def test_wilson_matches_known_intervals():
    # Reference values: Wilson score interval, z = 1.96 (Newcombe 1998, table I: 0/10 and 10/10 rows).
    lo, hi = R.wilson(0, 10)
    assert lo == 0 and hi == pytest.approx(0.2775, abs=1e-4)
    lo, hi = R.wilson(10, 10)
    assert lo == pytest.approx(0.7225, abs=1e-4) and hi == 1
    assert R.wilson(0, 0) == (None, None)


def _pair(system2=None, tools2=None):
    """Two OpenAI bodies: the second appends a user turn and optionally changes system or tools."""
    tools = [{"type": "function", "function": {"name": n, "description": f"{n} files.",
                                               "parameters": {"type": "object", "properties": {}}}}
             for n in ("read", "write", "grep")]
    sys1 = "You are a careful agent. " * 40 + "\nCurrent time: 2026-11-12T09:00:00Z."
    msgs = [{"role": "user", "content": "Step 0: read the file " * 10}]
    a = {"model": "m", "max_tokens": 8, "tools": tools, "messages": [{"role": "system", "content": sys1}] + msgs}
    b = copy.deepcopy(a)
    b["messages"][0]["content"] = system2 or sys1
    b["tools"] = tools2 or tools
    b["messages"].append({"role": "assistant", "content": "ok"})
    b["messages"].append({"role": "user", "content": "Step 1: grep it " * 10})
    return a, b, tools, sys1


def _verdict(mode, a, b):
    return R.classify_pair(a, b, mode)


def test_half_read_rule_moves_with_its_threshold():
    a, b, _, _ = _pair()
    b["messages"][0]["content"] = a["messages"][0]["content"]  # append only
    prev = len(R.E.PrefixCache.render(a)) // 4
    cached = int(prev * 0.45)  # under half of the shorter prompt, over 40%
    assert R.classify_pair(a, b, "full", cached=cached) == "evicted"
    with R.threshold("half_read", 0.4):
        assert R.classify_pair(a, b, "full", cached=cached) == "none"
    assert R.classify_pair(a, b, "full", cached=cached) == "evicted"


def test_masked_hash_is_what_tells_a_timestamp_from_an_edit():
    a, b, _, sys1 = _pair(system2=None)
    b["messages"][0]["content"] = sys1.replace("09:00:00", "17:42:05")
    assert _verdict("full", a, b) == "volatile_system"
    assert _verdict("raw", a, b) == "system_edit"
    assert _verdict("canonical", a, b) == "system_edit"


def test_canonical_hash_is_what_tells_key_order_from_a_catalog_change():
    a, b, tools, _ = _pair()
    reordered = copy.deepcopy(tools)
    reordered[1]["function"] = dict(reversed(list(reordered[1]["function"].items())))  # same tool, keys reversed
    b["tools"] = reordered
    assert _verdict("full", a, b) == "tool_reserialize"
    assert _verdict("raw", a, b) == "tool_catalog_change"


def test_the_ablation_switch_leaves_the_product_path_as_it_was():
    from prefixwise.fingerprint import Fingerprinter
    before = Fingerprinter.fingerprint_block
    with R.fingerprints("raw"):
        assert Fingerprinter.fingerprint_block is not before
    assert Fingerprinter.fingerprint_block is before


def test_two_changes_expect_the_first_in_prefix_order():
    rng = random.Random(3)
    conv = R.E.generated(rng, 10)
    state = R.E.State(conv, rng)
    for _ in range(5):
        state.next_body("m")
    # system (rendered first behind an engine) before tools before the conversation
    assert R.inject(state, ["tool_catalog_change", "system_edit"], rng)["expected"] == "system_edit"
    assert R.inject(state, ["history_edit", "tool_reserialize"], rng)["expected"] == "tool_reserialize"
    # same block: the wording edit decides, whatever order they were made in
    assert R.inject(state, ["system_edit", "volatile_system"], rng)["expected"] == "system_edit"


def test_capped_cache_evicts_least_recently_used_and_reads_shared_prefixes():
    c = R.CappedCache(cap_tokens=300)  # 1,200 characters
    p1 = "A" * 800
    assert c.lookup(p1) == (0, False)
    cached, evicted = c.lookup(p1 + "x" * 100)
    assert cached == 192 and not evicted  # 800 chars = 200 tokens, read in 16-token blocks
    c.lookup("B" * 1000)  # pushes the first conversation out
    cached, evicted = c.lookup(p1 + "x" * 200)
    assert cached == 0 and evicted


def test_threshold_patches_are_undone():
    code = classifier.classify.__code__
    with R.threshold("retry_window", 5):
        assert classifier.classify.__code__ is not code
    assert classifier.classify.__code__ is code
    lanes = collector.LANE_THREADS
    with R.threshold("lane_threads", 3):
        assert collector.LANE_THREADS == 3
    assert collector.LANE_THREADS == lanes
    with pytest.raises(AssertionError):
        R.patch_source(classifier.classify, ("no such text", "x"))


def test_retry_window_decides_retry_or_eviction():
    a, _, _, _ = _pair()
    # the same body twice, nothing read the second time, 30 s apart
    assert R.classify_pair(a, a, "full", gap=30, cached=0) == "retry_replay"
    with R.threshold("retry_window", 20):
        assert R.classify_pair(a, a, "full", gap=30, cached=0) == "evicted"


def test_prefixcash_mapping_follows_the_preregistered_rules():
    m = R.map_prefixcash
    assert m([], None) == "none"
    assert m(["dynamic_iso_datetime"], "system") == "volatile_system"
    assert m(["content_change"], "system") == "system_edit"
    assert m(["content_change"], "tools") == "tools:unresolved"
    assert m(["content_change"], "user") == "history_edit"
    assert m(["content_change"], "assistant") == "history_edit"
    assert m(["dynamic_number", "content_change"], "tool") == "tool_result_mutation"
    assert m(["cache_miss_despite_shared_prefix"], None) == "unexplained_miss"



def test_e5_set_reproduces_e5_scale_turn_for_turn(tmp_path):
    """The ablation's `full` arm is E5 itself: same requests, same verdicts as e5_scale.py --mock --seed 1."""
    import argparse
    args = argparse.Namespace(source="generated", limit=150, turns=10, seed=1, change_rate=0.35, mock=True,
                              model=R.MODEL, out=str(tmp_path))
    ref = R.E.run(args)["turns"]
    rows = R.drive(R.e5_events())
    assert [(t["label"], t["cause"]) for t in ref] == [(r["label"], r["cause"]) for r in rows]
    assert sum(r["label"] in R.E.CHANGES for r in rows) == 441


def test_a_key_order_change_counts_as_a_change():
    rng = random.Random(5)
    state = R.E.State(R.E.generated(rng, 10), rng)
    for _ in range(4):
        state.next_body("m")
    assert R.inject(state, ["tool_key_reserialize"], rng)["expected"] == "tool_reserialize"


def _reser_body():
    cfg = 'CONFIG={"name": "lint", "schema": {"type": "object", "properties": {"m": {"type": "string", ' \
          '"enum": ["fast", "safe"]}}, "required": ["m", "p"]}} END Caf\u00e9.'
    tool = {"type": "function", "function": {"name": "read", "description": "Read caf\u00e9 files.", "parameters": {
        "type": "object", "properties": {"m": {"type": "string", "enum": ["fast", "safe"]}}, "required": ["m", "p"]}}}
    return {"model": "m", "tools": [tool], "messages": [{"role": "system", "content": "Sys " + cfg},
                                                         {"role": "user", "content": "Step 0 " + cfg},
                                                         {"role": "user", "content": "Step 1"}]}


@pytest.mark.parametrize("loc,kind", R.RESER_KINDS)
def test_each_reserialization_changes_bytes_and_keeps_content(loc, kind):
    import json
    import unicodedata
    body = _reser_body()
    target = {"tools": 0, "message": 1}.get(loc)
    after = R.reser_apply(body, loc, kind, target)
    assert body == _reser_body()  # the input is not changed

    def content(v):  # independent: NFC text, embedded JSON parsed, keys and the two set arrays order-free
        if isinstance(v, dict):
            return {k: content(x) for k, x in v.items()}
        if isinstance(v, list):
            return sorted((content(x) for x in v), key=lambda x: json.dumps(x, sort_keys=True))
        if isinstance(v, str):
            v = unicodedata.normalize("NFC", v)
            if "CONFIG=" in v:
                head, rest = v.split("CONFIG=", 1)
                js, tail = rest.split(" END", 1)
                return [head, content(json.loads(js)), tail]
        return v
    assert content(after) == content(body)
    if loc == "body":  # only the wire bytes differ: the parse the product does gives the very same dict
        assert after == body and list(after) == list(body)
    else:
        assert json.dumps(after, ensure_ascii=False) != json.dumps(body, ensure_ascii=False)


def test_reserialization_events_inject_once_and_keep_sending_it():
    events = R.reser_events(seed=5, reps=1)
    assert events == R.reser_events(seed=5, reps=1)  # fixed seed, same traffic
    by_sid = {}
    for e in events:
        by_sid.setdefault(e["sid"], []).append(e)
    assert len(by_sid) == len(R.RESER_KINDS)
    for seq in by_sid.values():
        hit = [i for i, e in enumerate(seq) if e["label"] not in ("none", "first_write")]
        assert len(hit) == 1 and hit[0] >= 3
        e, before = seq[hit[0]], seq[hit[0] - 1]
        part = {"tools": lambda b: json.dumps(b["tools"]), "system": lambda b: json.dumps(b["messages"][0])}.get(e["loc"])
        if part:  # (serialized: dict equality ignores key order)
            assert part(e["body"]) != part(before["body"])
            assert all(part(later["body"]) == part(e["body"]) for later in seq[hit[0]:])
    one = {(e["loc"], e["kind"]): e for e in events if e["label"] not in ("none", "first_write")}
    # ALGORITHM.md 2.1: key order at any depth leaves canonical and masked equal; the request is parsed first.
    assert one["tools", "key_order"]["differs"]["full"] == ["raw"]
    assert one["body", "separators"]["differs"] == {"full": [], "raw": [], "canonical": []}
    assert not one["body", "separators"]["mock_sees"]
    assert one["tools", "key_order"]["mock_sees"]


def test_reserialization_outcome_tells_invisible_from_missed():
    row = {"expected": "tool_reserialize", "secondary": [], "mock_sees": True, "differs": {"full": ["raw"], "raw": ["raw"], "canonical": []}}
    assert R.reser_outcome(dict(row, cause="tool_reserialize"), "full") == "named"
    assert R.reser_outcome(dict(row, cause="tool_catalog_change"), "raw") == "other_cause"
    # No hash the mode keeps differs: a no-op if the cache read on, a miss the product cannot see if it did not.
    assert R.reser_outcome(dict(row, cause="none", mock_sees=False), "canonical") == "invisible"
    assert R.reser_outcome(dict(row, cause="evicted"), "canonical") == "missed"
    assert R.reser_outcome(dict(row, cause="unknown"), "full") == "missed"
    assert R.reser_outcome(dict(row, cause="none", secondary=["history_edit"]), "full") == "seen_nothing_lost"
    assert R.reser_outcome(dict(row, cause="none"), "full") == "missed"
    assert R.reser_outcome(dict(row, cause="none", mock_sees=False), "full") == "seen_nothing_lost"  # nothing to lose
