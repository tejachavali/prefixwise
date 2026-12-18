"""Changes OpenAI's Responses API makes without breaking the prompt cache (issue #233).

OpenAI's prompt-caching guide (read 2026-12-16):
- "Set `tool_choice` to `"none"` instead of removing the tool definitions", and "Use `allowed_tools` to
  restrict which tools are callable while keeping the supplied `tools` list stable". Neither is among the
  fields the guide lists as changing the cached prefix (model, tools, parallel_tool_calls, text.format,
  reasoning.effort, text.verbosity, image.context_compression, context_management).
- "Append this item to `input` to switch to `high` effort": `{"type": "configuration_update", "reasoning":
  {"effort": "high"}}`, top-level `reasoning` kept as it was.
- "Use a developer-role `additional_tools` input item to add tools during a thread."

So a Responses turn to OpenAI that only switches tool_choice between "auto", "none" and allowed_tools is
judged on what it sent, not as a re-rendered prompt (param_rendered); a forced tool, a reasoning change, a
Chat Completions request and a self-hosted engine (vLLM can leave the tools out of the prompt when
tool_choice is "none") are compared as before. The two input items were already appended messages; they
are tested here. The requests are built from the guide's shapes, not captured from the live API.
"""
import pytest
from test_classifier_verdicts import responses_usage
from test_responses_instructions import LATER, OPENING, conversation

from prefixwise.records import cache_neutral_tool_choice, prompt_params

MODEL = "gpt-6.2-sol"
RUN = {"type": "function", "name": "run", "parameters": {"type": "object", "properties": {}}}
ALLOWED = {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "run"}]}
HIT, MISS = 4992, 0  # of the second turn's 5,220 prompt tokens: the input the first turn cached; nothing


def second_turn(first_extra, second_extra, cached, second_input=LATER):
    first = {"model": MODEL, "tools": [RUN], "input": OPENING, **first_extra}
    second = {"model": MODEL, "tools": [RUN], "input": second_input, **second_extra}
    _, (_, row) = conversation(MODEL, first=first, second=second,
                               usages=(responses_usage(5200, 0), responses_usage(5220, cached)))
    return row


@pytest.mark.parametrize("before,after", [("auto", "none"), (None, "none"), ("none", "auto"), ("auto", ALLOWED),
                                          (ALLOWED, "none"), (ALLOWED, {**ALLOWED, "tools": []})])
def test_a_hit_after_a_cache_neutral_tool_choice_change_is_a_hit(before, after):
    """The turn read the input the first turn cached: on main it was param_rendered, a hit called a miss."""
    row = second_turn({} if before is None else {"tool_choice": before}, {"tool_choice": after}, HIT)
    assert (row.cause, row.avoidable_tokens) == ("none", 0)


def test_a_miss_after_a_cache_neutral_tool_choice_change_is_not_blamed_on_it():
    row = second_turn({"tool_choice": "auto"}, {"tool_choice": "none"}, MISS)
    assert row.cause != "param_rendered"
    assert row.cause == second_turn({"tool_choice": "auto"}, {"tool_choice": "auto"}, MISS).cause


@pytest.mark.parametrize("before,after", [
    ({"tool_choice": "auto"}, {"tool_choice": {"type": "function", "name": "run"}}),  # a forced tool
    ({"tool_choice": "auto"}, {"tool_choice": "required"}),  # not named by the guide
    ({"reasoning": {"effort": "low"}}, {"reasoning": {"effort": "high"}}),  # listed as changing the prefix
    ({"tool_choice": "none", "text": {"verbosity": "low"}}, {"tool_choice": "auto", "text": {"verbosity": "high"}}),
])
def test_a_change_the_guide_does_not_call_cache_neutral_is_still_compared(before, after):
    assert second_turn(before, after, MISS).cause == "param_rendered"


def test_appended_configuration_update_and_additional_tools_are_appends():
    """Both are input items: appended messages, never a tools or parameter change."""
    appended = LATER + [{"type": "configuration_update", "reasoning": {"effort": "high"}},
                        {"type": "additional_tools", "role": "developer", "tools": [
                            {"type": "function", "name": "grep", "parameters": {"type": "object"}}]},
                        {"role": "user", "content": "think harder"}]
    hit = second_turn({"reasoning": {"effort": "low"}}, {"reasoning": {"effort": "low"}}, HIT, appended)
    assert (hit.cause, hit.avoidable_tokens) == ("none", 0)
    miss = second_turn({}, {}, MISS, appended)
    assert miss.cause not in ("tool_catalog_change", "param_rendered", "system_edit")


def test_the_rule_is_openai_responses_only():
    """Chat Completions and a self-hosted engine keep comparing tool_choice; the digest itself is unchanged."""
    body = {"tool_choice": "none", "reasoning": {"effort": "low"}}
    assert set(prompt_params(body, responses=True)) == {"reasoning"}
    assert set(prompt_params(body)) == {"tool_choice", "reasoning"}
    assert prompt_params(body)["reasoning"] == prompt_params(body, responses=True)["reasoning"]
    assert [cache_neutral_tool_choice(v) for v in ("auto", "none", "required", ALLOWED, {"type": "function"},
                                                   {"type": "allowed_tools"}, None, ["none"])] == \
        [True, True, False, True, False, True, False, False]


def test_the_proxy_applies_it_to_openai_responses_without_an_engine():
    from test_classifier_verdicts import Edge
    proxy = Edge().proxy
    assert proxy._openai_responses("openai", "responses")
    assert not proxy._openai_responses("openai", "chat")
    assert not proxy._openai_responses("anthropic", "responses")
    proxy.engine = "vllm"
    assert not proxy._openai_responses("openai", "responses")


def test_explain_reads_the_same_rule_offline():
    """`prefixwise explain` on two saved Responses bodies: tool_choice none is no cause; on Chat Completions it is."""
    from prefixwise.explain import Turn, explain_pair
    first = {"model": MODEL, "tools": [RUN], "input": OPENING, "tool_choice": "auto"}
    second = {"model": MODEL, "tools": [RUN], "input": LATER, "tool_choice": "none"}
    assert explain_pair(Turn(first), Turn(second), "openai").cause != "param_rendered"
    chat = [{k: v for k, v in b.items() if k != "input"} | {"messages": b["input"]} for b in (first, second)]
    assert explain_pair(Turn(chat[0]), Turn(chat[1]), "openai").cause == "param_rendered"
