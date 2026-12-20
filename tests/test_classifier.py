from prefixwise.classifier import MissCause, RequestSnapshot, classify
from prefixwise.fingerprint import Fingerprinter

FP = Fingerprinter()


def snap(model="gpt-5.6", provider="openai", system="You are helpful.", tools=None, **kw):
    blocks = []
    if tools is not None:
        for tool in tools:
            blocks.append(("tools", tool))
    blocks.append(("system", system))
    blocks.append(("messages", {"role": "user", "content": "hello"}))
    return RequestSnapshot(model=model, provider=provider, blocks=FP.fingerprint_blocks(blocks), **kw)


def test_first_write():
    assert classify(None, snap()).cause is MissCause.FIRST_WRITE


def test_model_switch_is_legit():
    c = classify(snap(model="gpt-5.6"), snap(model="claude-sonnet-4.5"))
    assert c.cause is MissCause.MODEL_SWITCH and c.legit is True


def test_volatile_system_not_system_edit():
    prev = snap(system="Today is 2026-11-05.")
    curr = snap(system="Today is 2026-11-06.")
    c = classify(prev, curr)
    assert c.cause is MissCause.VOLATILE_SYSTEM and c.legit is False


def test_system_edit():
    c = classify(snap(system="Be helpful."), snap(system="Be concise and helpful."))
    assert c.cause is MissCause.SYSTEM_EDIT


def test_tool_reserialize_vs_catalog_change():
    tools_a = [{"name": "search", "description": "search the web"},
               {"name": "calc", "description": "calculate"}]
    tools_b = tools_a + [{"name": "fetch", "description": "fetch a url"}]
    # Same multiset, different order: TOOL_RESERIALIZE, not a catalog change.
    prev = snap(tools=tools_a)
    curr = snap(tools=list(reversed(tools_a)))
    assert classify(prev, curr).cause is MissCause.TOOL_RESERIALIZE
    c = classify(prev, snap(tools=tools_b))
    assert c.cause is MissCause.TOOL_CATALOG_CHANGE and c.legit is True


def test_compaction_rewrite_needs_event():
    prev = snap()
    prev.blocks = FP.fingerprint_blocks([("system", "You are helpful."),
                                         ("messages", {"role": "user", "content": "hello"}),
                                         ("messages", {"role": "assistant", "content": "hi"})])
    curr = snap()
    curr.blocks = FP.fingerprint_blocks([("system", "You are helpful."),
                                         ("messages", {"role": "user", "content": "different history"})])
    curr.compaction_event = True
    assert classify(prev, curr).cause is MissCause.COMPACTION_REWRITE
    curr.compaction_event = False
    assert classify(prev, curr).cause is MissCause.HISTORY_EDIT


def test_param_rendered():
    prev = snap()
    curr = snap()
    curr.params = {"tool_choice": "auto"}
    prev.params = {"tool_choice": "none"}
    assert classify(prev, curr).cause is MissCause.PARAM_RENDERED


def test_unknown_when_no_evidence():
    prev = snap(prompt_tokens=2000, cached_tokens=0)
    curr = snap(prompt_tokens=2000, cached_tokens=0)
    # Blocks equal, no param change, no TTL, no eviction: routing or unknown.
    assert classify(prev, curr).cause in (MissCause.ROUTING_MISS, MissCause.UNKNOWN)


def _conv(*msgs, system="You are helpful."):
    return [("system", system)] + [("messages", m) for m in msgs]


def test_append_only_growth_is_not_history_edit():
    u1 = {"role": "user", "content": "hi"}
    a1 = {"role": "assistant", "content": "hello"}
    u2 = {"role": "user", "content": "next question"}
    prev = RequestSnapshot(model="m", provider="vllm", blocks=FP.fingerprint_blocks(_conv(u1)),
                           prompt_tokens=2000, cached_tokens=0)
    curr = RequestSnapshot(model="m", provider="vllm", blocks=FP.fingerprint_blocks(_conv(u1, a1, u2)),
                           prompt_tokens=2400, cached_tokens=1900)
    assert classify(prev, curr).cause is MissCause.NONE


def test_append_with_cold_cache_is_not_history_edit():
    # Growth with cache_read 0 is a routing/unknown question, never HISTORY_EDIT.
    u1 = {"role": "user", "content": "hi"}
    prev = RequestSnapshot(model="m", provider="vllm", blocks=FP.fingerprint_blocks(_conv(u1)),
                           prompt_tokens=2000)
    curr = RequestSnapshot(model="m", provider="vllm",
                           blocks=FP.fingerprint_blocks(_conv(u1, {"role": "assistant", "content": "x"})),
                           prompt_tokens=2100, cached_tokens=0, gap_seconds=5)
    assert classify(prev, curr).cause is MissCause.ROUTING_MISS


def test_edit_inside_prior_prefix_is_history_edit():
    u1 = {"role": "user", "content": "hi"}
    a1 = {"role": "assistant", "content": "hello"}
    prev = RequestSnapshot(model="m", blocks=FP.fingerprint_blocks(_conv(u1, a1)))
    edited = {"role": "assistant", "content": "hello, edited"}
    curr = RequestSnapshot(model="m", blocks=FP.fingerprint_blocks(
        _conv(u1, edited, {"role": "user", "content": "more"})))
    assert classify(prev, curr).cause is MissCause.HISTORY_EDIT


def test_an_edit_behind_an_eviction_cost_nothing():
    """AgentX under memory pressure (2026-12-19): a history edit deep in the prompt, yet the read
    stopped at the first few tokens and KV events show that block was removed. Without the edit the
    read would have stopped there all the same, so the edit cost nothing: the eviction is the cause."""
    u1 = {"role": "user", "content": "hi"}
    a1 = {"role": "assistant", "content": "hello"}
    prev = RequestSnapshot(model="m", engine=True, prompt_tokens=2000,
                           blocks=FP.fingerprint_blocks(_conv(u1, a1)))
    edited = _conv(u1, {"role": "assistant", "content": "hello, edited"}, {"role": "user", "content": "more"})
    curr = RequestSnapshot(model="m", engine=True, prompt_tokens=2100, cached_tokens=6, gap_seconds=30,
                           evicted_blocks=3, resident_blocks=0, evicted_ahead=True,
                           blocks=FP.fingerprint_blocks(edited))
    c = classify(prev, curr)
    assert c.cause is MissCause.EVICTED and c.legit is not False
    assert MissCause.HISTORY_EDIT in c.secondary and c.evidence.startswith("confirmed")
    # Removed, but the request's own block there differs: the read stopped at the edit, the edit's.
    curr.evicted_ahead = False
    assert classify(prev, curr).cause is MissCause.HISTORY_EDIT
    # The block where the read stopped is still on the GPU: the edit is the cause.
    curr.evicted_blocks, curr.resident_blocks = 0, 12
    assert classify(prev, curr).cause is MissCause.HISTORY_EDIT


def test_truncated_history_is_history_edit():
    u1 = {"role": "user", "content": "hi"}
    a1 = {"role": "assistant", "content": "hello"}
    prev = RequestSnapshot(model="m", blocks=FP.fingerprint_blocks(_conv(u1, a1)))
    curr = RequestSnapshot(model="m", blocks=FP.fingerprint_blocks(_conv(u1)))
    assert classify(prev, curr).cause is MissCause.HISTORY_EDIT



def _pair(gap=None, ttl=None, cached=0, **curr_kw):
    prev = snap(prompt_tokens=2000)
    curr = snap(prompt_tokens=2000, cached_tokens=cached, gap_seconds=gap, ttl_seconds=ttl, **curr_kw)
    return classify(prev, curr)


def test_ttl_expired_only_when_cache_read_low():
    assert _pair(gap=900, ttl=300).cause is MissCause.TTL_EXPIRED
    assert _pair(gap=900, ttl=300, cached=1900).cause is MissCause.NONE  # cache survived


def test_routing_miss_needs_a_short_gap():
    assert _pair(gap=90).cause is MissCause.ROUTING_MISS  # past the 60 s retry window
    assert _pair(gap=200, ttl=3600).cause is MissCause.ROUTING_MISS
    c = _pair(gap=1200)  # 20 min, TTL unknown: expiry or routing, do not guess
    assert c.cause is MissCause.UNKNOWN and "unknown TTL" in c.evidence
    assert _pair(gap=None).cause is MissCause.UNKNOWN


def test_a_short_read_within_the_ttl_is_a_routing_miss_with_its_size():
    """An unchanged prefix that came back only in part, too soon to have expired: the same miss as a
    zero read, only smaller. It was `unknown` ("expiry or routing"), though no cache expires that fast."""
    c = _pair(gap=90, cached=150)  # past the 60 s retry window (identical bytes within it are a retry)
    assert c.cause is MissCause.ROUTING_MISS
    assert "read 150 of the 2,000-token unchanged prefix" in c.evidence
    assert _pair(gap=200, ttl=3600, cached=150).cause is MissCause.ROUTING_MISS
    assert "nothing read from cache" in _pair(gap=90).evidence


def test_a_short_read_past_the_ttl_or_with_no_timing_keeps_its_verdict():
    c = _pair(gap=900, ttl=300, cached=150)
    assert c.cause is MissCause.TTL_EXPIRED and "read 150 of the 2,000-token" in c.evidence
    c = _pair(gap=1200, cached=150)  # TTL unknown and past the shortest any provider keeps
    assert c.cause is MissCause.UNKNOWN and "unknown TTL" in c.evidence and "read 150 of" in c.evidence
    assert _pair(gap=None, cached=150).cause is MissCause.UNKNOWN
    assert _pair(gap=10, cached=1000).cause is MissCause.NONE  # half or more of the prefix: a hit


def _anthropic_pair(gap, cached, ttl=300, prev_breakpoint=True):
    prev = snap(model="claude-sonnet-5", provider="anthropic", prompt_tokens=80_000, cached_tokens=70_000,
                cache_written=10_000, has_breakpoint=prev_breakpoint)
    curr = snap(model="claude-sonnet-5", provider="anthropic", prompt_tokens=80_000, cached_tokens=cached,
                gap_seconds=gap, ttl_seconds=ttl, has_breakpoint=True)
    return classify(prev, curr)


def test_an_anthropic_part_read_after_five_minutes_is_not_called_routing():
    """A 1-hour breakpoint early in the prompt and a 5-minute one later: after 10 minutes only the
    1-hour part reads. The request's TTL is the longest (1 h), so the gap is "within" it, yet the
    5-minute part expired: not a routing miss. Found by review."""
    c = _anthropic_pair(gap=600, cached=15_000, ttl=3600)
    assert c.cause is MissCause.UNKNOWN and "5-minute breakpoint may have expired" in c.evidence
    assert _anthropic_pair(gap=120, cached=15_000, ttl=3600).cause is MissCause.ROUTING_MISS
    assert _anthropic_pair(gap=600, cached=0, ttl=3600).cause is MissCause.ROUTING_MISS  # nothing read: as before


def test_a_part_read_does_not_hide_a_first_write_or_a_retry():
    # The previous turn carried no breakpoint, so it wrote nothing; this turn read a part another
    # conversation wrote: still this conversation's first write.
    assert _anthropic_pair(gap=20, cached=3_000, prev_breakpoint=False).cause is MissCause.FIRST_WRITE
    prev = snap(prompt_tokens=8_000)
    curr = snap(prompt_tokens=8_000, cached_tokens=1_024, gap_seconds=5)  # the identical request again
    assert classify(prev, curr).cause is MissCause.RETRY_REPLAY

def test_evicted_only_when_cache_read_low():
    assert _pair(gap=30, evicted_blocks=1).cause is MissCause.EVICTED
    assert _pair(gap=30, cached=1900, evicted_blocks=1).cause is MissCause.NONE


def test_self_hosted_engine_miss_is_eviction_unless_events_rule_it_out():
    # gap 90 s: past the retry window. One engine: no routing. Without events the verdict is inferred and says so.
    c = _pair(gap=90, engine=True)
    assert c.cause is MissCause.EVICTED and c.evidence.startswith("inferred")
    # Events: this session's blocks removed -> confirmed.
    c = _pair(gap=90, engine=True, evicted_blocks=3, resident_blocks=0)
    assert c.cause is MissCause.EVICTED and c.evidence.startswith("confirmed")
    # Events: nothing removed and blocks still resident -> not an eviction.
    c = _pair(gap=90, engine=True, evicted_blocks=0, resident_blocks=12)
    assert c.cause is MissCause.UNKNOWN and c.evidence.startswith("not an eviction")
    # Events on but this session never attributed: back to the inference.
    assert _pair(gap=90, engine=True, evicted_blocks=0, resident_blocks=0).evidence.startswith("inferred")
    # A hosted provider is unchanged.
    assert _pair(gap=90).cause is MissCause.ROUTING_MISS


def test_fork_boundary_on_first_turn_only():
    first = snap(fork_parent_session_id="parent")
    c = classify(None, first)
    assert c.cause is MissCause.FORK_BOUNDARY and c.legit is True
    later = snap(fork_parent_session_id="parent", prompt_tokens=2000, cached_tokens=1900)
    assert classify(snap(prompt_tokens=2000), later).cause is MissCause.NONE


def _with_tool_results(*results, compaction=False):
    blocks = [("system", "You are helpful."), ("messages", {"role": "user", "content": "run it"})]
    blocks += [("tool_results", {"role": "tool", "tool_call_id": f"c{i}", "content": r})
               for i, r in enumerate(results)]
    return RequestSnapshot(model="m", blocks=FP.fingerprint_blocks(blocks), compaction_event=compaction)


def test_tool_result_mutation_and_clearing():
    prev = _with_tool_results("output A", "output B")
    assert classify(prev, _with_tool_results("output A", "output B", "output C")).cause \
        is not MissCause.TOOL_RESULT_MUTATION  # appending a result is growth
    c = classify(prev, _with_tool_results("output A (re-run)", "output B"))
    assert c.cause is MissCause.TOOL_RESULT_MUTATION and c.legit is False
    c = classify(prev, _with_tool_results("[cleared]", "output B", compaction=True))
    assert c.cause is MissCause.COMPACTION_REWRITE and c.legit is True


def test_anthropic_string_and_text_block_content_fingerprint_the_same():
    from prefixwise.proxy import extract_blocks

    a = {"system": "Be brief.", "messages": [{"role": "user", "content": "hi"}]}
    b = {"system": [{"type": "text", "text": "Be brief."}],
         "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
    fa = FP.fingerprint_blocks(extract_blocks(a, "anthropic"))
    fb = FP.fingerprint_blocks(extract_blocks(b, "anthropic"))
    assert [x.raw for x in fa] == [x.raw for x in fb]
    # OpenAI keeps the distinction (no such equivalence is documented there).
    assert extract_blocks(a, "openai") != extract_blocks(b, "openai")


def test_absent_usage_is_unknown_not_below_min_prefix():
    # Live probe 2026-11-06: an OpenAI turn came back with 0 prompt tokens.
    prev = snap(prompt_tokens=5857)
    curr = snap(prompt_tokens=0, cached_tokens=0, gap_seconds=2)
    assert classify(prev, curr).cause is MissCause.UNKNOWN



def test_replacing_a_one_shot_request_is_not_a_history_edit():
    """A single-message request replaced by another (side calls: titles,
    summaries) is a new conversation on the same prefix, not waste."""
    one = lambda text, cached: RequestSnapshot(  # noqa: E731
        model="m", provider="vllm", prompt_tokens=2000, cached_tokens=cached, gap_seconds=5,
        blocks=FP.fingerprint_blocks([("system", "Title it."), ("messages", {"role": "user", "content": text})]))
    c = classify(one("title for step 1", 0), one("title for step 2", 1900))
    assert c.cause is MissCause.NONE and MissCause.HISTORY_EDIT in c.secondary
    c = classify(one("title for step 1", 0), one("title for step 2", 0))
    # Nothing read: only the short system prompt before the message was shared, and nothing says it
    # was cached, so this is the new conversation's first write, with whether a shared part was
    # missed left open. It was called a routing miss, as if the whole prompt had been unchanged, and
    # kept as evidence of how long the cache lasts.
    assert c.cause is MissCause.FIRST_WRITE and c.legit is None and not c.cold_unchanged
    assert "a new conversation in this session" in c.evidence
