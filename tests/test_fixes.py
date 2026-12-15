import json

import pytest

from prefixwise.cli import main
from prefixwise.fixes import apply_fixes, canonical_tools, parse_fixes
from prefixwise.proxy import PrefixwiseProxy

A = {"type": "function", "function": {"name": "search", "parameters": {"type": "object", "properties": {}}}}
B = {"type": "function", "function": {"parameters": {"properties": {}, "type": "object"}, "name": "calc"}}


def test_canonical_tools_is_order_and_key_order_independent():
    one = canonical_tools([A, B])
    two = canonical_tools([json.loads(json.dumps(B)), json.loads(json.dumps(A))])
    assert json.dumps(one) == json.dumps(two)
    assert [t["function"]["name"] for t in one] == ["calc", "search"]
    # Anthropic / Responses shape: name at the top level.
    flat = canonical_tools([{"name": "z", "input_schema": {}}, {"name": "a", "input_schema": {}}])
    assert [t["name"] for t in flat] == ["a", "z"]


def test_apply_fixes_never_mutates_and_reports_what_changed():
    body = {"model": "m", "tools": [A, B], "messages": []}
    out, applied = apply_fixes(body, ("canonical_tools",))
    assert applied == ["canonical_tools"] and body["tools"] == [A, B]
    assert apply_fixes(body, ())[0] is body  # off: pass-through
    assert apply_fixes({"model": "m"}, ("canonical_tools",))[1] == []


def test_parse_fixes_rejects_unknown():
    assert parse_fixes("canonical_tools") == ("canonical_tools",)
    with pytest.raises(ValueError):
        parse_fixes("make_it_faster")


def test_proxy_with_fix_turns_reordered_tools_into_a_hit():
    """Off: a reordered tool list is TOOL_RESERIALIZE. On: the forwarded
    request is identical, so the turn is a plain append."""
    msgs = [{"role": "user", "content": "q"}]
    turn1 = {"model": "m", "session_id": "s", "tools": [A, B], "messages": msgs}
    turn2 = {**turn1, "tools": [B, A], "messages": msgs + [{"role": "assistant", "content": "a"},
                                                            {"role": "user", "content": "q2"}]}
    off, on = PrefixwiseProxy(mock=True), PrefixwiseProxy(mock=True, fixes=["canonical_tools"])
    for p in (off, on):
        p.handle("openai", dict(turn1))
    assert off.handle("openai", dict(turn2))[0]["cause"] == "tool_reserialize"
    result, entry = on.handle("openai", dict(turn2))
    assert result["cause"] == "none" and entry.fixes == "canonical_tools"


def test_fixes_command_ranks_by_predicted_savings(tmp_path, capsys):
    path = str(tmp_path / "l.db")
    proxy = PrefixwiseProxy(ledger_path=path, mock=True)
    msgs = [{"role": "user", "content": "q"}]
    proxy.handle("openai", {"model": "m", "session_id": "s", "tools": [A, B], "messages": msgs})
    proxy.handle("openai", {"model": "m", "session_id": "s", "tools": [B, A], "messages": msgs})
    assert main(["fixes", "--ledger", path, "--json"]) == 0
    recs = json.loads(capsys.readouterr().out)["recommendations"]
    assert recs[0]["cause"] == "tool_reserialize" and recs[0]["proxy_toggle"] == "canonical_tools"
    assert recs[0]["predicted_savings_tokens"] > 0
    main(["fixes", "--ledger", path])
    assert "prefixwise serve --fix canonical_tools" in capsys.readouterr().out


def test_the_advice_says_where_a_fix_flag_works(tmp_path, capsys):
    """#184: wrap and LiteLLM users were told to pass a proxy flag they cannot use. Wherever a --fix is
    named, one note says where it works and that elsewhere the change is the user's own."""
    from prefixwise.fixes import FIX_WHERE

    path = str(tmp_path / "l.db")
    proxy = PrefixwiseProxy(ledger_path=path, mock=True)
    msgs = [{"role": "user", "content": "q"}]
    proxy.handle("openai", {"model": "m", "session_id": "s", "tools": [A, B], "messages": msgs})
    proxy.handle("openai", {"model": "m", "session_id": "s", "tools": [B, A], "messages": msgs})
    for command in (["fixes"], ["report"]):
        main([*command, "--ledger", path])
        out = capsys.readouterr().out
        assert "--fix canonical_tools" in out and out.count(FIX_WHERE) == 1
        assert "prefixwise.wrap" in FIX_WHERE and "LiteLLM" in FIX_WHERE and "your own code" in FIX_WHERE
    # The report `prefixwise run` prints after a run: that user was behind the proxy, so no note.
    from prefixwise.findings import findings, render
    from prefixwise.ledger import Ledger
    after_run = render(findings(Ledger(path)), command="run")
    assert "prefixwise run --fix canonical_tools" in after_run and FIX_WHERE not in after_run
    # Avoidable waste with no fix to name (history_edit has none): no note.
    other = str(tmp_path / "o.db")
    proxy = PrefixwiseProxy(ledger_path=other, mock=True)
    system = [{"role": "system", "content": "You are careful. " * 300}]
    first = [{"role": "user", "content": "q1 " * 200}, {"role": "assistant", "content": "a1 " * 200},
             {"role": "user", "content": "q2"}]
    proxy.handle("openai", {"model": "gpt-5", "session_id": "s", "messages": system + first})
    edited = [{**first[0], "content": "Q1 " * 200}, *first[1:], {"role": "assistant", "content": "a2"},
              {"role": "user", "content": "q3"}]
    assert proxy.handle("openai", {"model": "gpt-5", "session_id": "s",
                                   "messages": system + edited})[0]["cause"] == "history_edit"
    for command in (["fixes"], ["report"]):
        main([*command, "--ledger", other])
        out = capsys.readouterr().out
        assert "rewritten" in out.lower() or "history_edit" in out  # the waste is reported ...
        assert FIX_WHERE not in out  # ... with no --fix, so no note


def test_canonical_tools_is_proven_with_evidence(tmp_path, capsys):
    """E4 live 2026-11-06 passed; the status must cite the committed run."""
    from pathlib import Path

    from prefixwise.fixes import FIX_STATUS

    status = FIX_STATUS["canonical_tools"]
    assert status["status"] == "proven"
    run = status["evidence"].split()[-1]
    assert (Path(__file__).resolve().parents[1] / run).exists()
    path = str(tmp_path / "l.db")
    proxy = PrefixwiseProxy(ledger_path=path, mock=True)
    msgs = [{"role": "user", "content": "q"}]
    proxy.handle("openai", {"model": "m", "session_id": "s", "tools": [A, B], "messages": msgs})
    proxy.handle("openai", {"model": "m", "session_id": "s", "tools": [B, A], "messages": msgs})
    main(["fixes", "--ledger", path, "--json"])
    rec = json.loads(capsys.readouterr().out)["recommendations"][0]
    assert rec["status"] == "proven" and "experiments/e4/runs/" in rec["evidence"]


# -- canonical_tools and Anthropic's thinking check (#231) ---------------------------------------------------

_TOOLS = [{"name": "write_file", "description": "w", "input_schema": {"type": "object", "properties": {}}},
          {"name": "read_file", "description": "r", "input_schema": {"type": "object", "properties": {}}}]
_THINK = {"role": "assistant", "content": [{"type": "thinking", "thinking": "Read it first.", "signature": "sig"},
                                          {"type": "text", "text": "Reading."}]}


def _claude(turns: int, marker_last: bool = True) -> dict:
    msgs = [{"role": "user", "content": [{"type": "text", "text": "fix the bug"}]}]
    for i in range(turns):
        msgs += [_THINK, {"role": "user", "content": [{"type": "text", "text": f"go on {i}"}]}]
    if marker_last:  # (a client's moving marker: on the newest message)
        msgs[-1] = {**msgs[-1], "content": [{**msgs[-1]["content"][0], "cache_control": {"type": "ephemeral"}}]}
    return {"model": "claude-fable-5-2", "max_tokens": 8, "system": "You are careful.",
            "thinking": {"type": "enabled", "budget_tokens": 1024}, "tools": [dict(t) for t in _TOOLS],
            "messages": msgs}


def _names(ctx) -> list:
    return [t["name"] for t in ctx["forward_body"]["tools"]]


def test_canonical_tools_sorts_an_anthropic_conversation_it_saw_from_its_first_request():
    p = PrefixwiseProxy(mock=True, fixes=["canonical_tools"])
    h = {"x-prefixwise-session-id": "s"}
    assert [_names(p.prepare("anthropic", _claude(n), h)) for n in range(3)] == [["read_file", "write_file"]] * 3


def test_canonical_tools_leaves_alone_an_anthropic_conversation_already_under_way(capsys):
    """Turned on (or the edge restarted) partway through a conversation that holds thinking blocks, sorting its
    tools would change them under those blocks, which Claude Fable 5.2 and Mythos 5.2 refuse with a 400. The
    conversation is left as sent, said once; a new conversation in the same session is sorted from its start."""
    p = PrefixwiseProxy(mock=True, fixes=["canonical_tools"])
    h = {"x-prefixwise-session-id": "s"}
    ctx = p.prepare("anthropic", _claude(2), h)
    assert _names(ctx) == ["write_file", "read_file"] and "canonical_tools" not in ctx.get("fixes_applied", [])
    assert _names(p.prepare("anthropic", _claude(3), h)) == ["write_file", "read_file"]  # and stays so
    assert capsys.readouterr().err.count("canonical_tools is left off") == 1
    other = _claude(0)
    other["messages"][0]["content"][0]["text"] = "another task"
    assert _names(p.prepare("anthropic", other, h)) == ["read_file", "write_file"]
    other["messages"] += [_THINK, {"role": "user", "content": "go on"}]
    assert _names(p.prepare("anthropic", other, h)) == ["read_file", "write_file"]


def test_a_first_request_with_an_assistant_prefill_is_a_first_request():
    p = PrefixwiseProxy(mock=True, fixes=["canonical_tools"])
    body = _claude(0, marker_last=False)
    body["messages"].append({"role": "assistant", "content": "{"})
    assert _names(p.prepare("anthropic", body, {"x-prefixwise-session-id": "s"})) == ["read_file", "write_file"]


def test_other_providers_are_sorted_mid_conversation_as_before():
    p = PrefixwiseProxy(mock=True, fixes=["canonical_tools"])
    tools = [{"type": "function", "function": {"name": n, "parameters": {"type": "object"}}}
             for n in ("write_file", "read_file")]
    body = {"model": "gpt-5.6", "tools": tools, "messages": [{"role": "user", "content": "fix"},
                                                             {"role": "assistant", "content": "ok"},
                                                             {"role": "user", "content": "go on"}]}
    ctx = p.prepare("openai", body, {"x-prefixwise-session-id": "s"})
    assert [t["function"]["name"] for t in ctx["forward_body"]["tools"]] == ["read_file", "write_file"]
