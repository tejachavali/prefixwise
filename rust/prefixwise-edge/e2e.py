"""End to end: the same conversation through the Python edge and through this crate, one collector, the same causes.

    python rust/prefixwise-edge/e2e.py        # from the repository root; needs `pip install -e .` and cargo

It starts a scripted Anthropic provider (the usage of each turn fixed by the turn's place in its conversation), a
collector (`prefixwise collect`) and a Python edge in front of the provider (`prefixwise serve --collector`). The
conversation is sent once through the Python edge and once through the example router (`examples/router.rs`: this
crate's tower layer around a reqwest call), each under its own session. Both edges send their records to the one
collector, which judges them; the check is that each turn's row is the same for both: cause, detail, legitimacy,
token counts, avoidable tokens and cost, error and status.

The turns make the collector name: a first write, a hit (after a tool call and its result, with a moved cache
marker that is not a change: #313's sorted keys), a volatile timestamp in the system prompt, a tool added, an edited
earlier message, a miss with nothing changed, a hit on a streamed answer, and an upstream error.
"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CRATE = Path(__file__).resolve().parent
KEY = "e2e-key"
CC = {"type": "ephemeral"}
TOOLS = [{"name": "run", "description": "Run a shell command.",
          "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}]
SYSTEM = "You are a careful coding agent. Follow the conventions of the repository you are in.\n" * 40


def system_at(stamp: str) -> list:
    return [{"cache_control": CC, "text": SYSTEM + f"Current time: {stamp}.", "type": "text"}]


def conversation() -> list[tuple[dict, int, dict]]:
    """(body, status, usage) per turn: each turn's body is the one before plus what came in, in a gateway's sorted
    keys. The usage is what a provider would report for that body against a live cache."""
    msgs: list = []
    base = {"max_tokens": 64, "model": "claude-sonnet-5-5", "system": system_at("2026-12-11T09:00:00Z"),
            "tools": TOOLS}
    turns = []

    def turn(body_changes: dict, usage: dict, status: int = 200):
        body = {**base, **body_changes, "messages": json.loads(json.dumps(msgs))}
        turns.append((body, status, usage))

    def u(inp, read, write, out=20):
        return {"input_tokens": inp, "cache_read_input_tokens": read, "cache_creation_input_tokens": write,
                "output_tokens": out}

    msgs.append({"content": [{"cache_control": CC, "text": "Fix the failing test.", "type": "text"}], "role": "user"})
    turn({}, u(10, 0, 2400))                                         # first_write
    msgs[-1] = {"content": "Fix the failing test.", "role": "user"}  # the marker moves on: a string now (#313)
    msgs.append({"content": [{"text": "Running it.", "type": "text"},
                             {"id": "toolu_1", "input": {"cmd": "pytest -x"}, "name": "run", "type": "tool_use"}],
                 "role": "assistant"})
    msgs.append({"content": [{"cache_control": CC, "content": "1 failed", "tool_use_id": "toolu_1",
                              "type": "tool_result"}], "role": "user"})
    turn({}, u(10, 2400, 60))                                        # none: a hit
    msgs[-1] = {"content": [{"content": "1 failed", "tool_use_id": "toolu_1", "type": "tool_result"}], "role": "user"}
    msgs.append({"content": [{"text": "Fixed.", "type": "text"}], "role": "assistant"})
    msgs.append({"content": [{"cache_control": CC, "text": "Thanks. Now the docs.", "type": "text"}], "role": "user"})
    base["system"] = system_at("2026-12-11T09:05:00Z")
    turn({}, u(10, 0, 2550))                                         # volatile_system
    msgs[-1] = {"content": "Thanks. Now the docs.", "role": "user"}
    msgs.append({"content": [{"text": "On it.", "type": "text"}], "role": "assistant"})
    msgs.append({"content": [{"cache_control": CC, "text": "And lint.", "type": "text"}], "role": "user"})
    base["tools"] = TOOLS + [{"name": "lint", "description": "Lint the code.",
                              "input_schema": {"type": "object", "properties": {}}}]
    turn({}, u(10, 0, 2650))                                         # tool_catalog_change
    msgs[0] = {"content": "Fix the failing test, please.", "role": "user"}  # an earlier message rewritten
    msgs[-1] = {"content": "And lint.", "role": "user"}
    msgs.append({"content": [{"text": "Linted.", "type": "text"}], "role": "assistant"})
    msgs.append({"content": [{"cache_control": CC, "text": "Commit it.", "type": "text"}], "role": "user"})
    turn({}, u(10, 0, 2700))                                         # history_edit
    msgs[-1] = {"content": "Commit it.", "role": "user"}
    msgs.append({"content": [{"text": "Committed.", "type": "text"}], "role": "assistant"})
    msgs.append({"content": [{"cache_control": CC, "text": "Push it.", "type": "text"}], "role": "user"})
    turn({}, u(10, 0, 2750))                                         # nothing changed, nothing read
    msgs[-1] = {"content": "Push it.", "role": "user"}
    msgs.append({"content": [{"text": "Pushed.", "type": "text"}], "role": "assistant"})
    msgs.append({"content": [{"cache_control": CC, "text": "Open a pull request.", "type": "text"}], "role": "user"})
    turn({"stream": True}, u(10, 2750, 40))                          # none: a hit, streamed
    turn({"max_tokens": 32}, {}, status=529)                          # an upstream error
    return turns


class Provider(BaseHTTPRequestHandler):
    """Answers each request with the usage scripted for its body (the same body gets the same answer from
    whichever edge sent it)."""
    script: dict = {}

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        for key in ("diagnostics",):  # (what the Python edge adds to a request: not part of the conversation)
            body.pop(key, None)
        status, usage = self.script.get(json.dumps(body, sort_keys=True), (400, None))
        if status < 400 and body.get("stream"):
            mid = f"msg_{abs(hash(json.dumps(body, sort_keys=True))) % 10**8}"
            first = {k: v for k, v in usage.items() if k != "output_tokens"} | {"output_tokens": 1}
            events = [{"type": "message_start", "message": {"id": mid, "type": "message", "role": "assistant",
                                                            "model": body["model"], "content": [], "usage": first}},
                      {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                      {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
                      {"type": "content_block_stop", "index": 0},
                      {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                       "usage": {"output_tokens": usage["output_tokens"]}},
                      {"type": "message_stop"}]
            data = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if status >= 400:
            out = {"type": "error", "error": {"type": "overloaded_error" if status == 529 else "invalid_request_error",
                                              "message": "scripted"}}
        else:
            out = {"id": f"msg_{abs(hash(json.dumps(body, sort_keys=True))) % 10**8}", "type": "message",
                   "role": "assistant", "model": body["model"], "content": [{"type": "text", "text": "ok"}],
                   "stop_reason": "end_turn", "usage": usage}
        data = json.dumps(out).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_up(url: str):
    for _ in range(100):
        try:
            urllib.request.urlopen(url + "/health", timeout=1)
            return
        except OSError:
            time.sleep(0.1)
    raise SystemExit(f"{url} did not come up")


def ledger_rows(path: str, session: str) -> list[tuple]:
    con = sqlite3.connect(path)
    cols = {r[1] for r in con.execute("PRAGMA table_info(entries)")}
    detail = "detail" if "detail" in cols else "NULL"
    rows = con.execute(f"SELECT cause, {detail}, prompt_tokens, cached_tokens, avoidable_tokens, error, status, "
                       "legit, avoidable_cost, native_reason "
                       "FROM entries WHERE session_id = ? ORDER BY id", (session,)).fetchall()
    con.close()
    return rows


def main() -> int:
    turns = conversation()
    Provider.script = {json.dumps(b, sort_keys=True): (status, usage) for b, status, usage in turns}
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    upstream_url = f"http://127.0.0.1:{upstream.server_address[1]}"

    tmp = tempfile.mkdtemp(prefix="prefixwise-e2e-")
    ledger = os.path.join(tmp, "ledger.db")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PREFIXWISE_")}
    env["PREFIXWISE_HMAC_KEY"] = KEY
    cport, eport = free_port(), free_port()
    collector_url, edge_url = f"http://127.0.0.1:{cport}", f"http://127.0.0.1:{eport}"
    procs = [subprocess.Popen(["prefixwise", "collect", "--port", str(cport), "--ledger", ledger], env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)]
    try:
        wait_up(collector_url)
        procs.append(subprocess.Popen(["prefixwise", "serve", "--port", str(eport), "--upstream", upstream_url,
                                       "--collector", collector_url], env=env,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT))
        wait_up(edge_url)

        # The Python edge.
        for body, _, _ in turns:
            req = urllib.request.Request(edge_url + "/v1/messages", data=json.dumps(body).encode(), method="POST",
                                         headers={"content-type": "application/json", "x-api-key": "sk-ant-test-e2e",
                                                  "x-prefixwise-session-id": "python-edge"})
            try:
                urllib.request.urlopen(req, timeout=30).read()
            except urllib.error.HTTPError as exc:
                exc.read()
            time.sleep(0.05)

        # This crate, through the example router.
        script = os.path.join(tmp, "turns.json")
        with open(script, "w") as f:
            json.dump([{"session": "rust-edge", "body": b} for b, _, _ in turns], f)
        subprocess.run(["cargo", "run", "-q", "--example", "router", "--features", "tower", "--",
                        upstream_url, collector_url, script], cwd=CRATE, env={**env, "ANTHROPIC_API_KEY": "sk-ant-test-e2e"},
                       check=True, stdout=subprocess.DEVNULL)

        deadline = time.time() + 20
        while time.time() < deadline:
            py, rs = ledger_rows(ledger, "python-edge"), ledger_rows(ledger, "rust-edge")
            if len(py) == len(rs) == len(turns):
                break
            time.sleep(0.25)
    finally:
        for p in reversed(procs):
            p.terminate()
            p.wait(10)
        upstream.shutdown()

    print(f"{'turn':<5} {'python edge':<48} {'rust edge':<48}")
    same = len(py) == len(rs) == len(turns)
    for i in range(max(len(py), len(rs))):
        a = py[i] if i < len(py) else None
        b = rs[i] if i < len(rs) else None
        same = same and a == b
        fmt = lambda r: "-" if r is None else f"{r[0] or r[5]} {r[1] or ''} {r[2]}/{r[3]} avoid {r[4]}".strip()
        print(f"{i + 1:<5} {fmt(a):<48} {fmt(b):<48} {'same' if a == b else 'DIFFERENT'}")
    print("identical causes per turn" if same else "the edges disagree")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
