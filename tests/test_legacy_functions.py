"""The older Chat Completions `functions` list and `function_call` (#184). Both are rendered into the
prompt as `tools` and `tool_choice` are; unread, a changed function catalog compared as unchanged and
the miss was put down to something else.

The request shapes are from OpenAI's API reference, not captured live: Create chat completion,
https://developers.openai.com/api/reference/resources/chat (read 2026-12-08). There `functions` is a list
of objects with `name`, an optional `description` and optional `parameters` (a JSON Schema object), and
`function_call` is "none", "auto" or {"name": ...}; both are marked deprecated in favour of `tools` and
`tool_choice`. The prompt order (functions with the tools, before the system prompt) is assumed from
`tools`, as no source says how the older field is rendered."""

import pytest

from prefixwise.explain import Turn, explain_pair
from prefixwise.fixes import apply_fixes
from prefixwise.proxy import PrefixwiseProxy, extract_blocks

WEATHER = {"name": "get_weather", "description": "Weather. " * 200,
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
TIME = {"name": "get_time", "description": "Time. " * 200, "parameters": {"type": "object", "properties": {}}}
FIRST = [{"role": "system", "content": "You are careful. " * 300}, {"role": "user", "content": "q"}]
NEXT = FIRST + [{"role": "assistant", "content": "a"}, {"role": "user", "content": "q2"}]


def _second(first_functions, second_functions, fixes=(), **second):
    p = PrefixwiseProxy(mock=True, fixes=fixes)
    p.handle("openai", {"model": "gpt-5", "session_id": "s", "functions": first_functions, "messages": FIRST})
    return p.handle("openai", {"model": "gpt-5", "session_id": "s", "functions": second_functions,
                               "messages": NEXT, **second})


@pytest.mark.parametrize("first, second, cause", [
    ([WEATHER], [TIME], "tool_catalog_change"),
    ([WEATHER, TIME], [TIME, WEATHER], "tool_reserialize"),
    ([WEATHER], [WEATHER], "none"),
])
def test_a_changed_function_list_is_named(first, second, cause):
    assert _second(first, second)[0]["cause"] == cause


def test_function_call_is_a_prompt_parameter():
    assert _second([WEATHER], [WEATHER], function_call={"name": "get_weather"})[0]["cause"] == "param_rendered"


def test_functions_are_tool_blocks_before_the_system_prompt():
    blocks = extract_blocks({"model": "gpt-5", "functions": [WEATHER, TIME], "messages": FIRST}, "openai")
    assert [role for role, _ in blocks] == ["tools", "tools", "system", "messages"]
    assert extract_blocks({"model": "gpt-5", "functions": "not a list", "messages": FIRST}, "openai")[0][0] == "system"


def test_explain_sees_it_too():
    prev = {"model": "gpt-5", "functions": [WEATHER], "messages": FIRST}
    curr = {"model": "gpt-5", "functions": [TIME], "messages": NEXT}
    assert explain_pair(Turn(body=prev), Turn(body=curr), provider="openai").cause == "tool_catalog_change"


def test_canonical_tools_orders_the_functions_list():
    body = {"model": "gpt-5", "functions": [WEATHER, TIME], "messages": FIRST}
    out, applied = apply_fixes(body, ("canonical_tools",))
    assert [f["name"] for f in out["functions"]] == ["get_time", "get_weather"] and applied == ["canonical_tools"]
    assert body["functions"][0] is WEATHER  # the client's body is not changed
    result, entry = _second([WEATHER, TIME], [TIME, WEATHER], fixes=("canonical_tools",))
    assert result["cause"] == "none" and entry.fixes == "canonical_tools"
