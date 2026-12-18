"""OpenHands names its root conversation to a gateway (SDK 1.66.0 and later, with OH_LLM_GATEWAY_ATTRIBUTION listing
the gateway's base URL): `x-openhands-root-session-id`, shared by the root's subagents. Prefixwise reads it as the
session and as the task, so OpenHands traffic gets cost per task across subagents with nothing more to set up (#264).

Source: the SDK's openhands-sdk/openhands/sdk/llm/call_context.py, read on 2026-12-17 on its main branch, when
openhands-sdk 1.72.0 was the latest release. `_gateway_attribution_headers` sends the header as
`LLMCallContext.root_session_id` (`self.root_session_id or conversation_id`: a child conversation keeps its parent's),
only to a provider named anthropic, openai, openai_like or litellm_proxy whose api_base is one of the base URLs in
OH_LLM_GATEWAY_ATTRIBUTION. The first version with it, 1.66.0 (2026-12-02), is #264's; the PyPI page does not say."""
import pytest

from prefixwise.intake_pool import partition_key
from prefixwise.proxy import PrefixwiseProxy

ROOT = "oh-root-6d1f0a2b"
HEADER = {"X-OpenHands-Root-Session-Id": ROOT}


def _turn(opening: str, n: int = 0) -> dict:
    msgs = [{"role": "system", "content": "You are OpenHands."}, {"role": "user", "content": opening}]
    for i in range(n):
        msgs += [{"role": "assistant", "content": f"step {i}"}, {"role": "user", "content": "go on"}]
    return {"model": "gpt-5.6", "messages": msgs}


def test_the_root_conversation_is_the_session_and_the_task():
    p = PrefixwiseProxy(mock=True)
    ctx = p.prepare("openai", _turn("fix the bug"), dict(HEADER))
    assert ctx["session_id"] == ROOT and ctx["task_id"] == ROOT and ctx["session_is_user"] is False


def test_turns_of_the_root_and_a_subagent_are_one_task_each_compared_with_its_own():
    p = PrefixwiseProxy(mock=True)
    p.handle("openai", _turn("fix the bug"), dict(HEADER))
    p.handle("openai", _turn("search the repo"), dict(HEADER))  # a subagent: its own opening message
    r, e = p.handle("openai", _turn("fix the bug", 1), dict(HEADER))
    assert r["cause"] != "first_write" and e.session_id == ROOT and e.task_id == ROOT


@pytest.mark.parametrize("over,session,task", [
    ({"x-prefixwise-session-id": "mine"}, "mine", ROOT),
    ({"x-prefixwise-task-id": "t-1"}, ROOT, "t-1"),
    ({"x-claude-code-session-id": "cc-1"}, "cc-1", ROOT),
    ({"x-session-id": "route-key"}, ROOT, ROOT),  # the generic routing key comes after a conversation's id
])
def test_named_ids_still_win_and_the_generic_routing_key_does_not(over, session, task):
    ctx = PrefixwiseProxy(mock=True).prepare("openai", _turn("fix the bug"), {**HEADER, **over})
    assert (ctx["session_id"], ctx["task_id"]) == (session, task)


def test_a_copy_goes_to_the_worker_of_the_session_the_proxy_names():
    """The intake's workers are chosen by the session a copy's headers name: in the proxy's order, so one
    session's copies are judged in one process."""
    root = {"request_headers": {**HEADER, "x-session-id": "per-agent"}}
    assert partition_key(root) == "h:" + ROOT
    assert partition_key({"request_headers": {"x-claude-code-session-id": "cc", "x-session-id": "k"}}) == "h:cc"
    assert partition_key({"request_headers": {"x-session-id": "k"}}) == "h:k"


def test_the_litellm_callback_reads_it_from_the_proxy_server_s_request_headers():
    pytest.importorskip("litellm")
    from prefixwise.litellm_callback import PrefixwiseCallback
    from prefixwise.sdk import Recorder

    c = PrefixwiseCallback(recorder=Recorder(":memory:"))
    for i, extra in enumerate([{}, {"litellm_session_id": "lt-1"}]):
        body = _turn("fix the bug")
        kw = {"litellm_call_id": f"c{i}", "call_type": "completion", "model": "gpt-5.6", "messages": body["messages"],
              "litellm_params": {"custom_llm_provider": "openai", "metadata": {},
                                 "proxy_server_request": {"headers": {"x-openhands-root-session-id": ROOT}}, **extra},
              "additional_args": {"complete_input_dict": body}}
        c._record(kw, {"id": f"r{i}", "model": "gpt-5.6", "choices": [],
                       "usage": {"prompt_tokens": 100, "completion_tokens": 1}}, None, None)
    with c.recorder.ledger.reader() as conn:
        got = conn.execute("SELECT session_id, task_id FROM entries ORDER BY id").fetchall()
    assert [tuple(r) for r in got] == [(ROOT, ROOT), ("lt-1", ROOT)]  # LiteLLM's own session id still wins
