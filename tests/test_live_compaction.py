"""A compaction read from the request itself on the live path (#235): Claude Code and Codex put a summary into the
conversation (read from their published code: see proxy.CLAUDE_CODE_SUMMARY and CODEX_SUMMARY), and the first
request that carries a given summary is the compaction, with no client flag. Every later request carries the same
summary and is compared as usual."""
from test_details import MORE, USER, a_usage, body, proxy, turn

from prefixwise.proxy import CLAUDE_CODE_SUMMARY, CODEX_SUMMARY, PrefixwiseProxy, compaction_summaries

CC_SUMMARY = {"role": "user", "content": [{"type": "text", "text": CLAUDE_CODE_SUMMARY + " The summary below covers "
                                           "the earlier portion of the conversation.\n\nSummary:\n1. Fixed the bug."}]}


def _run(summary):
    p = proxy([a_usage(write5=8_000), a_usage(read=8_000, write5=100, fresh=50), a_usage(write5=3_000, fresh=0),
               a_usage(read=3_000, write5=60, fresh=40)])
    turn(p, body([USER]))
    turn(p, body(MORE))
    compacted = turn(p, body([summary]))
    after = turn(p, body([summary, {"role": "assistant", "content": "Continuing."}, {"role": "user", "content": "go"}]))
    return compacted, after


def test_claude_code_s_compaction_is_named_from_its_summary_and_only_once():
    compacted, after = _run(CC_SUMMARY)
    assert (compacted.cause, compacted.legit, compacted.avoidable_tokens) == ("compaction_rewrite", True, 0)
    assert after.cause == "none"  # the next request carries the same summary: compared as usual


def test_a_rewrite_without_a_summary_is_still_an_edit():
    plain = {"role": "user", "content": "Summary of the conversation so far: fixed the bug."}
    compacted, _ = _run(plain)
    assert compacted.cause == "history_edit" and not compacted.legit


def test_the_summaries_are_found_in_each_shape_and_nowhere_else():
    codex_text = CODEX_SUMMARY + "Fixed the parser; tests pass."
    found = {
        "claude code, string content": compaction_summaries({"messages": [{"role": "user", "content": CC_SUMMARY[
            "content"][0]["text"]}]}),
        "claude code, blocks": compaction_summaries({"messages": [CC_SUMMARY]}),
        "codex, responses input": compaction_summaries({"input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "fix it"}]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": codex_text}]}]}),
        "codex, remote compaction": compaction_summaries({"input": [{"type": "compaction", "encrypted_content": "gAAA"}]}),
        "codex, older name": compaction_summaries({"input": [{"type": "compaction_summary", "encrypted_content": "gAAB"}]}),
    }
    assert all(len(v) == 1 for v in found.values()), found
    assert len({v[0] for v in found.values()}) == 4  # (the two Claude Code shapes are the same text)
    for body_ in ({"messages": [{"role": "assistant", "content": CC_SUMMARY["content"]}]},  # not the user's
                  {"messages": [{"role": "user", "content": "Quote: " + CLAUDE_CODE_SUMMARY}]},  # not at its start
                  {"input": [{"type": "message", "role": "user", "content": CODEX_SUMMARY.rstrip("\n")}]},  # no break
                  {"messages": [USER]}):
        assert compaction_summaries(body_) == [], body_


def test_a_summary_is_a_compaction_once_per_session_and_model():
    p = PrefixwiseProxy(mock=True)
    codex = {"model": "gpt-6", "input": [{"type": "compaction", "encrypted_content": "gAAA"},
                                        {"type": "message", "role": "user", "content": "go on"}]}
    seen = [p._compacted("s", codex), p._compacted("s", codex), p._compacted("t", codex),
            p._compacted("s", {**codex, "model": "gpt-6-mini"})]
    assert [bool(x) for x in seen] == [True, False, True, True]
    nothing = {"model": "gpt-6", "input": [{"type": "message", "role": "user", "content": "go on"}]}
    assert p._compacted("s", nothing) == []


def test_a_failed_compaction_request_leaves_its_retry_the_compaction():
    """From the review of #358: the summary is remembered when the request is prepared, before the answer. A
    compaction request that fails (a 529) and is sent again must leave the retry the compaction, not a
    history_edit with its tokens counted as waste: a failed request's summaries are forgotten (record_failure).
    One answered stays seen."""
    p = PrefixwiseProxy(mock=True)
    body = {"model": "claude-sonnet-5-5", "max_tokens": 64, "messages": [CC_SUMMARY]}
    headers = {"x-prefixwise-session-id": "s"}
    first = p.prepare("anthropic", dict(body), dict(headers))
    assert first["compaction_event"] is True
    p.record_failure(first, 529, {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
    retry = p.prepare("anthropic", dict(body), dict(headers))
    assert retry["compaction_event"] is True  # the summary was forgotten with the failure
    p.finalize(retry, 200, {"id": "msg_1", "model": "claude-sonnet-5-5", "usage": {"input_tokens": 10,
                                                                               "output_tokens": 1}})
    after = p.prepare("anthropic", dict(body), dict(headers))
    assert after["compaction_event"] is False  # answered: seen, so the next request is no compaction


def test_the_proxy_reads_it_on_the_way_in():
    p = PrefixwiseProxy(mock=True)
    ctx = p.prepare("anthropic", body([CC_SUMMARY]), {"x-prefixwise-session-id": "s"})
    assert ctx["compaction_event"] is True
    again = p.prepare("anthropic", body([CC_SUMMARY, {"role": "assistant", "content": "ok"},
                                        {"role": "user", "content": "go"}]), {"x-prefixwise-session-id": "s"})
    assert again["compaction_event"] is False
