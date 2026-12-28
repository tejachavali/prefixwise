"""End to end: one conversation through the Python edge and through this crate, one collector, the same verdicts.

    python rust/prefixwise-edge/e2e.py        # from the repository root; needs `pip install -e .` and cargo

It starts a scripted Anthropic provider (each turn's usage fixed by its body, so either edge gets the same answer),
a collector (`prefixwise collect`) behind a tee that keeps every record it is sent, and a Python edge in front of
the provider (`prefixwise serve --collector`). The conversation is sent three times, each under its own session:

- `python`: every turn through the Python edge;
- `rust`: every turn through the example router (`examples/router.rs`: this crate's tower layer around reqwest);
- `mixed`: turns alternating between the two edges. The collector compares each turn with the previous one, so here
  it compares a Rust record with a Python one: any hash the two edges make differently (a block, a prefix key, a
  message digest, a breakpoint) turns a hit into a miss.

Then a second session sends the first turn again through each edge (`python-2`, and `rust-2` in the same router
process as `rust`): each edge remembers the first session's write, so both rows must carry the sub-reason
`shared_prefix_not_reused`.

It passes when, for each session, every turn's ledger row has the cause the scenario is built to produce
(EXPECTED), the three sessions' rows are the same (cause, legitimacy, token counts, avoidable tokens and cost, error,
status), and the records the two edges sent for the same turn are the same, field by field, apart from what names
the session, the request and the edge, the clock (a time to first token is compared as present or not), and segment
digests (keyed with a salt each process makes for itself).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CRATE = Path(__file__).resolve().parent
KEY = "e2e-key"
MARK = {"type": "ephemeral"}  # a cache marker
TOOLS = [{"name": "run", "description": "Run a shell command.",
          "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}]
SYSTEM = "You are a careful coding agent. Follow the conventions of the repository you are in.\n" * 40
IMAGE = "iVBORw0KGgo" + "A" * 1400 + "=="
HEADERS = {"content-type": "application/json", "anthropic-version": "2023-06-01", "x-api-key": "sk-ant-test-e2e"}

# What the collector must name on each turn, as the scenario is built (conversation()).
EXPECTED = ["first_write", "none", "volatile_system", "tool_catalog_change", "history_edit", "routing_miss",
            "none", "none", "param_rendered", "none", "none", "none", "overloaded_error"]

# ...and on another session's first turn, sent after the first session's write: the sub-reason, which only an edge
# that remembers other sessions' writes can give.
SHARED = "shared_prefix_not_reused"


def usage(inp, read, write, out=20):
    return {"input_tokens": inp, "cache_read_input_tokens": read, "cache_creation_input_tokens": write,
            "output_tokens": out}


def conversation() -> list[tuple[dict, int, dict]]:
    """(body, status, usage) per turn, in a gateway's sorted keys: each body is the previous one plus what came in.
    The usage is what a provider with a live cache would report for that body."""
    msgs: list = []
    base = {"max_tokens": 64, "model": "claude-sonnet-5-5", "tools": TOOLS,
            "system": [{"cache_control": MARK, "text": SYSTEM + "Current time: 2026-12-11T09:00:00Z.", "type": "text"}]}
    turns = []

    def turn(changes: dict, use: dict, status: int = 200):
        turns.append(({**base, **changes, "messages": json.loads(json.dumps(msgs))}, status, use))

    def next_turn(reply: list, user: list):
        """The marker moves on: the last user message loses it (a string again, #313), the reply and a new marked
        user message are added."""
        last = msgs[-1]["content"]
        if isinstance(last, list) and len(last) == 1 and last[0].get("type") == "text":
            msgs[-1] = {"content": last[0]["text"], "role": "user"}
        else:
            msgs[-1] = {"content": [{k: v for k, v in b.items() if k != "cache_control"} for b in last],
                        "role": "user"}
        msgs.append({"content": reply, "role": "assistant"})
        msgs.append({"content": [*user[:-1], {**user[-1], "cache_control": MARK}], "role": "user"})

    def text(t):
        return {"text": t, "type": "text"}

    msgs.append({"content": [{**text("Fix the failing test."), "cache_control": MARK}], "role": "user"})
    turn({}, usage(10, 0, 2400))                                                       # 1 first_write
    next_turn([text("Running it."), {"id": "toolu_1", "input": {"cmd": "pytest -x"}, "name": "run",
                                     "type": "tool_use"}],
              [{"content": "1 failed", "tool_use_id": "toolu_1", "type": "tool_result"}])
    turn({}, usage(10, 2400, 60))                                                      # 2 none
    next_turn([text("Fixed.")], [text("Thanks. Now the docs.")])
    base["system"] = [{"cache_control": MARK, "text": SYSTEM + "Current time: 2026-12-11T09:05:00Z.", "type": "text"}]
    turn({}, usage(10, 0, 2550))                                                       # 3 volatile_system
    next_turn([text("On it.")], [text("And lint.")])
    base["tools"] = TOOLS + [{"name": "lint", "description": "Lint the code.",
                              "input_schema": {"type": "object", "properties": {}}}]
    turn({}, usage(10, 0, 2650))                                                       # 4 tool_catalog_change
    msgs[0] = {"content": "Fix the failing test, please.", "role": "user"}             # an earlier message rewritten
    next_turn([text("Linted.")], [text("Commit it.")])
    turn({}, usage(10, 0, 2700))                                                       # 5 history_edit
    next_turn([text("Committed.")], [text("Push it.")])
    turn({}, usage(10, 0, 2750))                                                       # 6 routing_miss
    next_turn([text("Pushed.")], [text("Café, ré́sumé, 日本語, \U0001F600: write the notes.")])
    turn({"stream": True}, usage(10, 2750, 40))                                        # 7 none, streamed
    next_turn([text("Notes written.")], [{"source": {"data": IMAGE, "media_type": "image/png", "type": "base64"},
                                          "type": "image"}, text("What does this screenshot show?")])
    turn({}, usage(10, 2800, 600))                                                     # 8 none: an image
    next_turn([text("A login form.")], [text("Run the tests.")])
    turn({"tool_choice": {"name": "run", "type": "tool"}}, usage(10, 0, 3420))         # 9 param_rendered
    next_turn([text("All pass.")], [text("Thanks.")])
    turn({"tool_choice": {"name": "run", "type": "tool"}}, usage(10, 3420, 30))        # 10 none
    # Resumable Messages (#428): a paused turn sent back with its token, then resumed with one more block in the same
    # assistant message. Without each edge's `paused:` and `cuts:` the grown message reads as a history_edit.
    resumed = {"tool_choice": {"name": "run", "type": "tool"}, "resumption": {"token": "rt_e2e_token"}}
    msgs.append({"content": [text("Part one of the summary.")], "role": "assistant"})
    turn(resumed, usage(10, 3460, 20))                                                 # 11 none, paused
    msgs[-1] = {"content": [text("Part one of the summary."), text("Part two.")], "role": "assistant"}
    turn(resumed, usage(10, 3460, 30))                                                 # 12 none, resumed
    turn({"max_tokens": 32}, {}, status=529)                                           # 13 an upstream error
    assert len(turns) == len(EXPECTED)
    return turns


def digest(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


class Provider(BaseHTTPRequestHandler):
    """Answers each request with the usage scripted for its body. A body it does not know is a failure of the check
    (an edge changed what it forwards), not an answer."""
    script: dict = {}
    unknown: list = []

    def log_message(self, *a):
        pass

    def reply(self, status: int, data: bytes, kind: str):
        self.send_response(status)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        body.pop("diagnostics", None)  # what the Python edge adds to a request (diagnostics chaining)
        key = digest(body)
        if key not in self.script:
            self.unknown.append(sorted(body))
            return self.reply(400, b'{"type": "error", "error": {"type": "unknown_body"}}', "application/json")
        status, use = self.script[key]
        mid = "msg_" + key[:16]
        if status >= 400:
            return self.reply(status, json.dumps({"type": "error", "error": {"type": "overloaded_error",
                                                                             "message": "scripted"}}).encode(),
                              "application/json")
        if body.get("stream"):
            events = [{"type": "message_start", "message": {"id": mid, "type": "message", "role": "assistant",
                                                            "model": body["model"], "content": [],
                                                            "usage": {**use, "output_tokens": 1}}},
                      {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                      {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
                      {"type": "content_block_stop", "index": 0},
                      {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                       "usage": {"output_tokens": use["output_tokens"]}},
                      {"type": "message_stop"}]
            data = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()
            return self.reply(200, data, "text/event-stream")
        out = {"id": mid, "type": "message", "role": "assistant", "model": body["model"],
               "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "usage": use}
        self.reply(200, json.dumps(out).encode(), "application/json")


class Tee(BaseHTTPRequestHandler):
    """In front of the collector's ingest: keeps every record, then forwards the batch unchanged."""
    collector = ""
    records: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        data = self.rfile.read(int(self.headers["content-length"]))
        self.records.extend(json.loads(data).get("records", []))
        headers = {k: v for k, v in self.headers.items() if k.lower() in ("content-type", "x-prefixwise-token")}
        req = urllib.request.Request(self.collector + self.path, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                status, body = r.status, r.read()
        except urllib.error.HTTPError as exc:
            status, body = exc.code, exc.read()
        self.send_response(status)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def start(args: list[str], env: dict, procs: list) -> str:
    """A `prefixwise` server on a port the OS picks; its URL, read from the line it prints."""
    proc = subprocess.Popen([sys.executable, "-m", "prefixwise", *args, "--port", "0"], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    procs.append(proc)
    deadline = time.time() + 30
    while time.time() < deadline:
        line = proc.stdout.readline()
        found = re.search(r"on (http://[\d.]+:\d+)", line or "")
        if found:
            threading.Thread(target=lambda: [None for _ in proc.stdout], daemon=True).start()  # keep the pipe drained
            return found.group(1)
        if not line and proc.poll() is not None:
            break
    raise SystemExit(f"prefixwise {args[0]} did not start")


def serve_in_thread(handler) -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


ROW = ("cause", "detail", "legit", "prompt_tokens", "cached_tokens", "avoidable_tokens", "avoidable_cost", "error", "status")


def rows(ledger: str, session: str) -> list[dict]:
    con = sqlite3.connect(ledger)
    try:
        got = con.execute(f"SELECT {', '.join(ROW)} FROM entries WHERE session_id = ? ORDER BY id", (session,))
        return [dict(zip(ROW, r)) for r in got.fetchall()]
    except sqlite3.OperationalError:  # (no table yet)
        return []
    finally:
        con.close()


def wait_rows(ledger: str, session: str, n: int):
    deadline = time.time() + 30
    while len(rows(ledger, session)) < n:
        if time.time() > deadline:
            raise SystemExit(f"session {session}: {len(rows(ledger, session))} of {n} rows reached the ledger")
        time.sleep(0.05)


def via_python(edge_url: str, session: str, body: dict):
    req = urllib.request.Request(edge_url + "/v1/messages", data=json.dumps(body).encode(), method="POST",
                                 headers={**HEADERS, "x-prefixwise-session-id": session})
    try:
        urllib.request.urlopen(req, timeout=30).read()
    except urllib.error.HTTPError as exc:
        exc.read()


def via_rust(router: Path, provider_url: str, collector_url: str, session: str, bodies: list[dict], tmp: str, env,
             then: tuple[str, dict] | None = None):
    script = os.path.join(tmp, f"turns-{session}.json")
    with open(script, "w") as f:
        json.dump([{"session": session, "body": b} for b in bodies]
                  + ([{"session": then[0], "body": then[1]}] if then else []), f)
    subprocess.run([str(router), provider_url, collector_url, script], env=env, check=True,
                   stdout=subprocess.DEVNULL)


# What names the session, the request and the edge, and the clock: everything else in two edges' records of the same
# turn must be the same.
AGES = ("fanout_age", "shared_age", "volatile_shared_age")
UNCOMPARED = ("session_id", "request_id", "sent_at", "done_at", "latency_ms", "overhead_ms")


def comparable(record: dict) -> dict:
    r = {k: v for k, v in record.items() if k not in UNCOMPARED}
    r["facts"] = {k: v for k, v in r["facts"].items() if k not in ("sent_at", "done_at")}
    for k in AGES:  # (seconds between two of an edge's requests: whether there is one, not its value)
        r["facts"][k] = r["facts"][k] is not None
    for b in r["blocks"]:
        # (segment digests are keyed with a salt each process makes for itself: never comparable across edges)
        b["volatile"] = [v for v in b["volatile"] if not v.startswith(("edge:", "segments:"))]
        # (a streamed answer's time to its first bytes is the clock, like latency_ms: whether it is there, not its
        # milliseconds, which differ by one between two edges timing the same stream)
        b["volatile"] = ["ttft:" if v.startswith("ttft:") else v for v in b["volatile"]]
    return r


def differences(a, b, path="") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b)) for d in differences(a.get(k, "<absent>"), b.get(k, "<absent>"),
                                                                           f"{path}.{k}")]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{path}[{i}]")]
    return [] if a == b else [f"{path}: {json.dumps(a)[:80]} != {json.dumps(b)[:80]}"]


def main() -> int:
    turns = conversation()
    Provider.script = {digest(b): (status, use) for b, status, use in turns}
    tmp = tempfile.mkdtemp(prefix="prefixwise-e2e-")
    ledger = os.path.join(tmp, "ledger.db")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PREFIXWISE_")}
    env["PREFIXWISE_HMAC_KEY"] = KEY
    env["ANTHROPIC_API_KEY"] = HEADERS["x-api-key"]  # the router's credential: the same workspace as the Python run's
    procs: list = []
    servers: list = []
    try:
        subprocess.run(["cargo", "build", "-q", "--locked", "--example", "router", "--features", "tower"], cwd=CRATE, check=True)
        router = CRATE / "target" / "debug" / "examples" / "router"
        upstream, provider_url = serve_in_thread(Provider)
        servers.append(upstream)
        Tee.collector = start(["collect", "--ledger", ledger], env, procs)
        tee, collector_url = serve_in_thread(Tee)
        servers.append(tee)
        edge_url = start(["serve", "--upstream", provider_url, "--collector", collector_url], env, procs)
        bodies = [b for b, _, _ in turns]

        for body in bodies:
            via_python(edge_url, "python", body)
        # Then another session sends the first turn again, through the same edge: the edge knows another session
        # wrote these tools and this system prompt (shared_age, shared_write_pos). One router process for both.
        via_python(edge_url, "python-2", bodies[0])
        via_rust(router, provider_url, collector_url, "rust", bodies, tmp, env, then=("rust-2", bodies[0]))
        for i, body in enumerate(bodies):  # one record at a time, so the collector judges them in this order
            if i % 2 == 0:
                via_python(edge_url, "mixed", body)
            else:
                via_rust(router, provider_url, collector_url, "mixed", [body], tmp, env)
            wait_rows(ledger, "mixed", i + 1)
        for session in ("python", "rust"):
            wait_rows(ledger, session, len(turns))
        for session in ("python-2", "rust-2"):
            wait_rows(ledger, session, 1)
        got = {s: rows(ledger, s) for s in ("python", "rust", "mixed")}
        second = {s: rows(ledger, s)[0] for s in ("python-2", "rust-2")}
    finally:
        for p in reversed(procs):
            p.terminate()
        for p in reversed(procs):
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
        for s in servers:
            s.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)

    failures = [f"the provider was sent a body the scenario does not have: {k}" for k in Provider.unknown]
    print(f"{'turn':<5} {'expected':<20} {'python':<22} {'rust':<22} {'mixed (odd: python, even: rust)':<22}")
    for i, want in enumerate(EXPECTED):
        line = [r[i] if i < len(r) else None for r in got.values()]
        names = [(r["cause"] or r["error"]) if r else "-" for r in line]
        print(f"{i + 1:<5} {want:<20} {names[0]:<22} {names[1]:<22} {names[2]:<22}")
        if any(n != want for n in names):
            failures.append(f"turn {i + 1}: expected {want}, got {names}")
        # (the mixed session's detail can differ: its edges have seen the other sessions, e.g. its first turn
        # follows the python session's write through the same Python edge, shared_prefix_not_reused)
        elif not (line[0] == line[1] and {**line[1], "detail": None} == {**line[2], "detail": None}):
            failures.append(f"turn {i + 1}: rows differ: {line}")

    by = {}
    for rec in Tee.records:
        by.setdefault(rec["session_id"], []).append(rec)
    py, rs = by.get("python", []), by.get("rust", [])
    if len(py) != len(turns) or len(rs) != len(turns):
        failures.append(f"records: {len(py)} from the Python edge, {len(rs)} from the Rust edge, {len(turns)} turns")
    for i, (a, b) in enumerate(zip(py, rs)):
        diff = differences(comparable(a), comparable(b))
        failures += [f"turn {i + 1} record{d}" for d in diff]
    names = [f"{r['cause']}/{r['detail']}" for r in second.values()]
    print(f"another session, the first turn again: expected first_write/{SHARED}, python {names[0]}, rust {names[1]}")
    if any(n != f"first_write/{SHARED}" for n in names):
        failures.append(f"another session's first turn: expected first_write/{SHARED}, got {names}")
    elif second["python-2"] != second["rust-2"]:
        failures.append(f"another session's first turn: rows differ: {second}")
    p2, r2 = by.get("python-2", []), by.get("rust-2", [])
    if len(p2) != 1 or len(r2) != 1:
        failures.append(f"another session's first turn: {len(p2)} Python record(s), {len(r2)} Rust")
    else:
        if p2[0]["facts"]["shared_age"] is None:
            failures.append("another session's first turn: the Python edge saw no shared write (the check is void)")
        failures += [f"another session's first turn, record{d}" for d in differences(comparable(p2[0]),
                                                                                    comparable(r2[0]))]
        py, rs = py + p2, rs + r2
    print(f"records compared field by field: {min(len(py), len(rs))} pairs")

    for f in failures:
        print("FAIL", f)
    print("the two edges agree on every turn" if not failures else f"{len(failures)} failure(s)")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
