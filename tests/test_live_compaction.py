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
    seen = []
    for n, (session, b) in enumerate([("s", codex), ("s", codex), ("t", codex), ("s", {**codex, "model": "gpt-6-mini"})]):
        keys = p._compacted(session, b, f"r{n}")
        with p._lock:
            p._settle_summaries({"request_id": f"r{n}", "summaries_first": keys}, answered=True)
        seen.append(keys)
    assert [bool(x) for x in seen] == [True, False, True, True]
    nothing = {"model": "gpt-6", "input": [{"type": "message", "role": "user", "content": "go on"}]}
    assert p._compacted("s", nothing, "r9") == []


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


_BODY = {"model": "claude-sonnet-5-5", "max_tokens": 64, "messages": [CC_SUMMARY]}
_HEADERS = {"x-prefixwise-session-id": "s"}
_OK = {"id": "msg_1", "model": "claude-sonnet-5-5", "usage": {"input_tokens": 10, "output_tokens": 1}}
_BUSY = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}


def _send(p):
    return p.prepare("anthropic", dict(_BODY), dict(_HEADERS))


def test_a_retry_sent_while_the_compaction_request_is_in_flight_is_the_compaction_too():
    """From the review of #358: the client timed out and sent the compaction request again while the first was
    still in flight, so the retry was judged before the first's failure was recorded, and came out a history_edit.
    A summary no answered request has carried is a compaction on each request that carries it, until one is
    answered."""
    p = PrefixwiseProxy(mock=True)
    first = _send(p)
    retry = _send(p)  # the first has not come back yet
    assert (first["compaction_event"], retry["compaction_event"]) == (True, True)
    p.record_failure(first, 529, _BUSY)
    p.finalize(retry, 200, _OK)
    assert _send(p)["compaction_event"] is False  # answered: seen


def test_an_in_flight_retry_keeps_the_summary_when_the_first_is_answered_and_it_fails():
    p = PrefixwiseProxy(mock=True)
    first, retry = _send(p), _send(p)
    p.finalize(first, 200, _OK)
    p.record_failure(retry, 529, _BUSY)  # another request carried it and was answered: still seen
    assert _send(p)["compaction_event"] is False


def test_a_retry_after_both_in_flight_requests_failed_is_the_compaction():
    p = PrefixwiseProxy(mock=True)
    first, retry = _send(p), _send(p)
    p.record_failure(first, 529, _BUSY)
    p.record_failure(retry, 200, error="upstream_dropped")  # a stream cut off is a failure upstream too
    assert _send(p)["compaction_event"] is True


def test_a_200_prefixwise_could_not_record_keeps_the_summary_seen():
    """From the review of #358: a 200 that was answered but not recorded (not_recorded: the HTTP handler's
    finalize_safely, an unreadable stream, the SDK's recorder) is no failure upstream. The summary stays seen, so the
    next request is no compaction. Only an error status or a failure upstream lets it go."""
    p = PrefixwiseProxy(mock=True)
    p.record_failure(_send(p), 200, error="not_recorded")
    assert _send(p)["compaction_event"] is False
    q = PrefixwiseProxy(mock=True)
    q.finalize_safely(_send(q), 200, ["not", "an", "object"])  # recorded as not_recorded
    assert _send(q)["compaction_event"] is False
    r = PrefixwiseProxy(mock=True)
    r.record_failure(_send(r), 200, error="overloaded_error")  # an error event in a 200 stream: a failure upstream
    assert _send(r)["compaction_event"] is True


def test_the_turn_after_a_streamed_compaction_waits_for_its_record_and_is_no_compaction():
    """From the review of #358: a streamed answer reaches the client before it is recorded (begin_recording), so
    the next turn can come in while the compaction request is still in flight. It waits for that record
    (_await_recording) before its summaries are read, so it is compared as usual: a tool result edited on it is
    counted, not excused as the compaction's rewrite."""
    import threading

    p = PrefixwiseProxy(mock=True)
    first = _send(p)
    recording = p.begin_recording(first, "msg_1")  # the client has the whole stream
    waiting, real_wait = threading.Event(), p._await_recording

    def spy(*args):
        waiting.set()
        real_wait(*args)

    p._await_recording = spy
    nxt = {}
    later = dict(_BODY, messages=[CC_SUMMARY, {"role": "assistant", "content": "Continuing."},
                                  {"role": "user", "content": "go"}])
    t = threading.Thread(target=lambda: nxt.update(ctx=p.prepare("anthropic", later, dict(_HEADERS))))
    t.start()
    assert waiting.wait(5)
    p.finalize(first, 200, _OK)
    p.end_recording(first, recording)
    t.join(5)
    assert first["compaction_event"] is True and nxt["ctx"]["compaction_event"] is False


def test_a_carrier_never_settled_is_taken_as_answered_after_the_upstream_timeout():
    from types import SimpleNamespace

    from prefixwise.proxy import UPSTREAM_TIMEOUT
    now = [1_000.0]
    p = PrefixwiseProxy(mock=True)
    p.clock = SimpleNamespace(time=lambda: now[0])
    _send(p)  # never answered nor failed
    now[0] += 30
    assert _send(p)["compaction_event"] is True  # still in flight
    now[0] += UPSTREAM_TIMEOUT
    assert _send(p)["compaction_event"] is False


def test_a_failed_compaction_whose_row_cannot_be_built_is_let_go_too():
    """#391: record_failure returned before it let go of the summaries when the failure's record could not be built, so
    the request stayed in flight, and its retry over ten minutes later was a history_edit, counted as waste."""
    from types import SimpleNamespace

    from prefixwise.proxy import UPSTREAM_TIMEOUT
    now = [1_000.0]
    p = PrefixwiseProxy(mock=True)
    p.clock = SimpleNamespace(time=lambda: now[0])
    first = _send(p)
    build = p._record

    def broken(*args, **kwargs):
        raise ValueError("a bug")

    p._record = broken
    p.record_failure(first, 529, _BUSY)
    p._record = build
    now[0] += UPSTREAM_TIMEOUT + 60
    assert _send(p)["compaction_event"] is True


def test_the_proxy_reads_it_on_the_way_in():
    p = PrefixwiseProxy(mock=True)
    ctx = p.prepare("anthropic", body([CC_SUMMARY]), {"x-prefixwise-session-id": "s"})
    assert ctx["compaction_event"] is True
    p.finalize(ctx, 200, _OK)
    again = p.prepare("anthropic", body([CC_SUMMARY, {"role": "assistant", "content": "ok"},
                                        {"role": "user", "content": "go"}]), {"x-prefixwise-session-id": "s"})
    assert again["compaction_event"] is False
