"""Write the pinned traces `benchmarks/harnesses.py` reads by default: one small log per importer format.

    python benchmarks/traces/build.py          # rewrites benchmarks/traces/*/ (deterministic: same bytes each time)

They are built by hand, in the shapes the importers read (Claude Code's session log, Codex's rollout log, a
gateway's JSON Lines request log) and the importer tests use, with no real content: no prompt, no path, no id
from a real session. So they show what the benchmark measures and how, not how any harness behaves: each has a
handful of requests and one or two misses of a known cause, chosen so the table shows every kind of row (a hit,
a legitimate miss, an expected miss kept out of the score, a miss counted against the prompts, and one nothing
explains). A real trace (a public dataset, pinned by its hash) goes in a folder of its own with a `trace.json`;
`tests/test_harness_benchmark.py` fails when these files and this script disagree.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
T0 = datetime(2026, 11, 7, 9, 0, tzinfo=timezone.utc)
FIXTURE_VERSION = "0.0.0-fixture"  # what each trace says its harness's version is: no real release


def ts(seconds: float) -> str:
    return (T0 + timedelta(seconds=seconds)).isoformat().replace("+00:00", "Z")


def _jsonl(lines: list[dict]) -> str:
    return "".join(json.dumps(x, sort_keys=True) + "\n" for x in lines)


def _manifest(harness: str, source: str, log: str, what: str) -> dict:
    """trace.json: who the trace is of, which importer reads it, where its logs are in the folder (`log`, what
    `prefixwise import <source> --path` is given), and where it came from."""
    return {"harness": harness, "source": source, "log": log,
            "provenance": f"synthetic fixture (benchmarks/traces/build.py): {what}"}


# -- Claude Code: ~/.claude/projects/<project>/<session>.jsonl ----------------------------------------------

def claude_code() -> dict[str, str]:
    lines, n = [], 0

    def user(t):
        lines.append({"type": "user", "timestamp": ts(t), "version": FIXTURE_VERSION,
                      "message": {"role": "user", "content": "x"}})

    def reply(t, read=0, w1h=0, w5=0, fresh=50):
        nonlocal n
        n += 1
        usage = {"input_tokens": fresh, "output_tokens": 20, "cache_read_input_tokens": read,
                 "cache_creation_input_tokens": w5 + w1h,
                 "cache_creation": {"ephemeral_5m_input_tokens": w5, "ephemeral_1h_input_tokens": w1h}}
        lines.append({"type": "assistant", "timestamp": ts(t), "version": FIXTURE_VERSION, "requestId": f"req_cc{n}",
                      "promptCacheRequested": "1h" if w1h else "5m",
                      "message": {"id": f"msg_cc{n}", "model": "claude-opus-5-5", "usage": usage,
                                  "content": [{"type": "text", "text": "y"}]}})

    user(0); reply(5, w1h=20000)                       # first request: written
    user(30); reply(35, read=20000, w1h=500)           # hit
    user(60); reply(65, read=20500, w1h=400)           # hit
    user(4000); reply(4005, w1h=21000)                 # over an hour later: expired (expected, not counted)
    user(4030); reply(4035, read=21000, w1h=300)       # hit
    lines.append({"type": "system", "subtype": "compact_boundary", "timestamp": ts(4060),
                  "compactMetadata": {"preTokens": 21300, "postTokens": 6000}})
    user(4065); reply(4070, w1h=6000)                  # compacted: legitimate
    user(4100); reply(4105, read=6000, w1h=200)        # hit
    user(4130); reply(4135, fresh=6300)                # nothing in the log explains it: unknown
    return {"projects/-fixture/session-1.jsonl": _jsonl(lines)}


# -- Codex: ~/.codex/sessions/<y>/<m>/<d>/rollout-*.jsonl ---------------------------------------------------

def codex() -> dict[str, str]:
    def line(t, kind, payload):
        return {"timestamp": ts(t), "type": kind, "payload": payload}

    def record(t, rid, inp, cached, write=0):
        u = {"input_tokens": inp, "cached_input_tokens": cached, "cache_write_input_tokens": write,
             "output_tokens": 10, "reasoning_output_tokens": 0, "total_tokens": inp + 10}
        return line(t, "token_usage_record", {"thread_id": "th-fixture", "turn_id": "t", "session_id": "s",
                                              "root_turn_id": "t", "response_id": rid, "usage": u,
                                              "turn_token_usage": u, "thread_token_usage": u})

    tools = [{"name": n, "description": "d", "parameters": {"type": "object", "properties": {}}}
             for n in ("read", "edit", "shell")]
    lines = [line(0, "session_meta", {"id": "th-fixture", "timestamp": ts(0), "cli_version": FIXTURE_VERSION}),
             line(1, "turn_context", {"model": "gpt-5.6"}),
             line(2, "dynamic_tools_updated", {"thread_id": "th-fixture", "tools": tools}),
             record(5, "resp_cx1", 12000, 0, 12000),     # first request
             record(15, "resp_cx2", 12500, 11800),       # hit
             line(20, "dynamic_tools_updated", {"thread_id": "th-fixture", "tools": tools[1:] + tools[:1]}),
             record(25, "resp_cx3", 13000, 0, 13000),    # the same tools in another order: waste, counted
             record(35, "resp_cx4", 13500, 12800),       # hit
             line(40, "compacted", {"message": "summary"}),
             record(45, "resp_cx5", 6000, 0, 6000),      # compacted: legitimate
             record(55, "resp_cx6", 6400, 5900)]         # hit
    return {"sessions/2026/11/07/rollout-2026-11-07T09-00-00-th-fixture.jsonl": _jsonl(lines)}


# -- a gateway's request log: any harness, OpenAI chat completions ------------------------------------------

def gateway() -> dict[str, str]:
    tools = [{"type": "function", "function": {"name": n, "description": "d " * 40,
                                               "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}
             for n in ("read_file", "run_tests")]
    base = "You are a coding agent. " * 120
    messages = [{"role": "user", "content": "Fix the failing test."}]
    out, prompt = [], 3000

    def call(t, system, cached):
        nonlocal prompt, messages
        n = len(out) + 1
        body = {"model": "gpt-5.6-luna", "tools": tools, "messages": [{"role": "system", "content": system}, *messages]}
        out.append({"start_time": t, "end_time": t + 2.0,
                    "request_headers": {"user-agent": f"fixture-agent/{FIXTURE_VERSION}",
                                        "x-session-id": "gw-fixture"},
                    "request": body,
                    "response": {"id": f"chatcmpl-gw{n}", "object": "chat.completion", "model": "gpt-5.6-luna",
                                 "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                                              "finish_reason": "stop"}],
                                 "usage": {"prompt_tokens": prompt, "completion_tokens": 10,
                                           "prompt_tokens_details": {"cached_tokens": cached}}}})
        messages = messages + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": f"next {n}"}]
        prompt += 200

    t0 = T0.timestamp()
    call(t0, base + "Time now: 2026-11-07 09:00:00.", 0)          # first request
    call(t0 + 20, base + "Time now: 2026-11-07 09:00:00.", 2944)  # hit
    call(t0 + 40, base + "Time now: 2026-11-07 09:00:40.", 0)     # the time in the system prompt moved: waste, counted
    call(t0 + 60, base + "Time now: 2026-11-07 09:00:40.", 3328)  # hit
    return {"requests.jsonl": _jsonl(out)}


TRACES = {
    "claude-code-fixture": (_manifest("Claude Code", "claude-code", "projects",
                                      "one session: hits, an expiry after an idle hour, a compaction, one miss the log "
                                      "does not explain"), claude_code),
    "codex-fixture": (_manifest("Codex", "codex", ".",
                                "one thread: hits, the same dynamic tools sent in another order, a compaction"), codex),
    "gateway-fixture": (_manifest("any harness, through a gateway", "gateway", "requests.jsonl",
                                  "one OpenAI chat conversation from a gateway's request log: hits, a time written into "
                                  "the system prompt"), gateway),
}


def files() -> dict[str, str]:
    """Every file of every pinned trace, relative to benchmarks/traces/, and its text."""
    out = {}
    for name, (manifest, build) in TRACES.items():
        out[f"{name}/trace.json"] = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        for rel, text in build().items():
            out[f"{name}/{rel}"] = text
    return out


def main() -> None:
    for rel, text in files().items():
        path = HERE / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"wrote benchmarks/traces/{rel}")


if __name__ == "__main__":
    main()
