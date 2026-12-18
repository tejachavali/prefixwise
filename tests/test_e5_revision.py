"""E5 revision harness: ablation switch, harder injections, capped mock, threshold patches, baseline mapping."""

import copy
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
