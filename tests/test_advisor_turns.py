"""An advisor turn's usage is the sum of its model calls (claude-code #114031, read 2026-12-14): its
`usage.iterations` holds message, advisor_message, message, each `message` reading the whole context, and the
top-level counts add the two. The next turn reads what the last `message` call left, so comparing it with the
sum makes an ordinary hit look like a partial miss short by about the new tail."""
from test_classifier_verdicts import OPUS, last_marked, scripted

SYS = [{"type": "text", "text": "You are a coding agent. " * 300, "cache_control": {"type": "ephemeral"}}]


def call(read, write, fresh=10):
    return {"input_tokens": fresh, "cache_read_input_tokens": read, "cache_creation_input_tokens": write,
            "output_tokens": 50}


def advisor_turn(first, last):
    """Top-level usage summing the two `message` iterations, as the API sends an advisor turn."""
    adv = {"type": "advisor_message", **call(0, 0), "output_tokens": 300}
    total = {k: first[k] + last[k] for k in ("input_tokens", "cache_read_input_tokens",
                                             "cache_creation_input_tokens", "output_tokens")}
    return {**total, "iterations": [{"type": "message", **first}, adv, {"type": "message", **last}]}


def conversation(n):
    msgs = []
    for i in range(n):
        msgs += [{"role": "user", "content": f"step {i} " * 40}, {"role": "assistant", "content": f"done {i}"}]
    return last_marked(msgs + [{"role": "user", "content": f"step {n} " * 40}])


def test_the_turn_after_an_advisor_turn_is_a_hit_not_a_partial_miss():
    proxy = scripted([
        call(0, 3_000),                                        # turn 1 writes the prefix
        # the advisor turn: two reads of the whole context; the second call's own tail (200 fresh tokens, after its
        # breakpoint) is never cached, so turn 3 reads under half of the summed prompt, as in the issue (85,217 of
        # 172,738)
        advisor_turn(call(3_000, 100), call(3_100, 120, fresh=200)),
        call(3_220, 400),                                      # turn 3 reads what the last call left, writes its tail
    ])
    causes = [proxy.handle("anthropic", {"model": OPUS, "max_tokens": 9, "system": SYS, "messages": conversation(i)},
                           {"x-prefixwise-session-id": "adv"})[0]["cause"] for i in range(3)]
    assert causes[2] == "none", causes
