"""The copy intake: gateways in other languages send a copy of each call after it ends (GLOSSARY.md: Copy, Intake).

    prefixwise collect --port 8081
    curl -X POST http://127.0.0.1:8081/api/v1/copies -d '[{"start_time": ..., "end_time": ..., "request": {...},
         "response": {...}, "request_headers": {"x-prefixwise-session-id": "..."}}]'

A gateway that is not written in Python cannot run the LiteLLM callback or `prefixwise.wrap`, and a proxy in its
request path is a change to make carefully. Instead, after each response, it sends the collector a copy of what it
sent and what came back, in the background, and never waits for it. A copy has the shape of a line of a gateway's
request log (`prefixwise.gateway_import`: request body, response with usage, start and end time, headers with the
session and owner, status, provider), and is judged the way `import gateway` judges that line: through the proxy's
own pipeline, on the call's own clock (`gateway_import.Replay`), so it gets the verdict the proxy would have given.
Rows go to the collector's own ledger, beside the records its edges send, as edge `prefixwise-intake/<version>`.

POST /api/v1/copies takes a JSON array of copies, one copy, or NDJSON (one copy per line), and answers 202 at
once with {"queued", "dropped", "rejected"}. The sender never waits on the judging:

- the queue is bounded (QUEUE_SIZE copies, MAX_BYTES of their compact JSON, held copies included; parsed in
  memory a copy takes several times its JSON); a copy that does
  not fit is dropped and counted, never waited for. A copy that is not one (no request body, no response object,
  no start time) is rejected and counted. Both are in /health ("intake") and /metrics;
- one thread judges. Each copy is held WINDOW seconds after it arrives (PREFIXWISE_INTAKE_WINDOW, default 2), then
  the held copies' events are taken in the order of their own start, first-byte and end times. Copies of
  concurrent calls that arrive out of order, within the window of each other, are judged in the order the calls
  happened. A call whose copy comes later than that (it started before a call already judged: a long call
  overlapping short ones by more than the window) is still judged, at its own times, and counted `late`; the
  in-flight checks then cannot see that it overlapped the calls judged before it arrived;
- a copy's request body and response are in this process's memory from when it arrives until its response is
  recorded (the window, plus the time to judge what is ahead of it), never written, logged or sent anywhere.
  Anthropic message threads are kept as on any edge (SECURITY.md). On shutdown the copies held are judged for at
  most 5 seconds (PrefixwiseProxy.close); the rest are let go unjudged;
- a copy with an error status (400 or more) is a failed request's row, whatever its response body.

Needs the `ingest` scope (prefixwise.auth); a key bound to an org binds its copies to it (bind_org). Copies sent
twice are judged twice: unlike a log file, nothing here can tell a retry from a second identical call.
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time

from . import __version__
from .gateway_import import HEADER_KEYS, Replay, entry_of, owner_headers, pipeline
from .records import OrgMismatch
from .records import valid_edge

PATH = "/api/v1/copies"
EDGE = f"prefixwise-intake/{__version__}"  # the edge a copy's row is recorded as (GLOSSARY.md: Edge, Intake)
WINDOW = float(os.environ.get("PREFIXWISE_INTAKE_WINDOW", "2"))  # seconds each copy is held for the others to come
# Copies held at once, judged or waiting. Each is held WINDOW seconds, so at most QUEUE_SIZE / WINDOW copies a
# second are judged (1,000 held capped the intake at 500 a second: measured 2026-12-12); memory is bounded by MAX_BYTES.
QUEUE_SIZE = int(os.environ.get("PREFIXWISE_INTAKE_COPIES", "20000"))
MAX_BYTES = int(os.environ.get("PREFIXWISE_INTAKE_BYTES", str(256 * 1024 * 1024)))  # their request bytes
POLL_SECONDS = 0.05
# A copy's own fields read as the headers the proxy reads, where neither its recorded headers nor its request body
# name them (the owner's, team / org / project, are read so by gateway_import already): who sent it, and the
# gateway's trace context.
LABEL_FIELDS = {"session_id": "x-prefixwise-session-id", "agent_id": "x-prefixwise-agent-id",
                "task_id": "x-prefixwise-task-id", "traceparent": "traceparent", "tracestate": "tracestate"}
EDGE_HEADER = "x-prefixwise-edge"
# Edge names Prefixwise records its own rows as: a copy cannot take one, so the `edge` dimension keeps them apart.
RESERVED_EDGES = ("prefixwise-", "import-", "litellm")


def sender_edge(value) -> str | None:
    """A sender's name for itself, with an optional version (records.valid_edge: `my-router/1.4.0`), unless it
    is one of Prefixwise's own edges' names; None otherwise."""
    if not valid_edge(value) or value.split("/")[0].lower().startswith(RESERVED_EDGES):
        return None
    return value


def copy_entry(raw) -> dict | None:
    """One copy as the replay takes it (gateway_import.entry_of), with its labels and trace context from its own
    fields where its headers and request body name none, and the sender's edge (its `edge` field, else the
    X-Prefixwise-Edge header: the first that is one, see sender_edge); otherwise the intake's own (EDGE)."""
    entry = entry_of(raw, "copy")
    if entry is None:
        return None
    headers, body = entry["headers"], entry["body"]
    for field, header in LABEL_FIELDS.items():
        value = raw.get(field)
        if header not in headers and field not in body and isinstance(value, str) and value:
            headers[header] = value
    named = headers.pop(EDGE_HEADER, None)  # Prefixwise's own header: not one of the request's
    entry["edge"] = sender_edge(raw.get("edge")) or sender_edge(named) or EDGE
    return entry


def _read(raw):
    """A copy as the replay takes it, or None when it is not one, whatever it holds: one copy that cannot be read
    is refused and counted, never the others with it."""
    if not isinstance(raw, dict):
        return None
    try:
        return copy_entry(raw)
    except Exception:  # noqa: BLE001 - a copy built to break the reader is refused like any other
        return None


def parse_copies(data: bytes) -> list:
    """The copies in a request body: a JSON array, one JSON object, or NDJSON. Raises ValueError."""
    text = data.decode("utf-8-sig").strip()  # (a byte order mark, as some writers add, is not JSON)
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except ValueError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]  # NDJSON (raises if not)
    return parsed if isinstance(parsed, list) else [parsed]


def bind_org(copies: list, org: str) -> None:
    """Hold copies sent with a key bound to `org` (prefixwise.auth) to it. The org a copy names is the one its row
    would get (gateway_import.owner_headers: its X-Prefixwise-Org header, else its `org` field); when any names
    another, the whole request is refused (records.OrgMismatch), so nothing of it is half-written. Then each copy's
    headers name `org`, as a proxied request's do."""
    from .proxy import OWNER_HEADERS

    header = OWNER_HEADERS["org"]
    for raw in copies:
        if isinstance(raw, dict):  # (anything else is not a copy: rejected and counted by offer())
            named = owner_headers(raw).get(header)
            if named is not None and named != org:
                raise OrgMismatch(org, named, "copy")
    for raw in copies:
        if isinstance(raw, dict):
            _logged_headers(raw)[header] = org


def _logged_headers(raw: dict) -> dict:
    """The headers dict gateway_import reads from a copy (the first of HEADER_KEYS it finds), its owner's org header
    taken out in every spelling; a new one, at `request_headers`, when it has none."""
    from .proxy import OWNER_HEADERS

    for name in HEADER_KEYS:
        spelled = [k for k in raw if str(k).lower() == name]
        if spelled and raw[spelled[-1]] is not None:  # (as gateway_import._get reads them: the last spelling)
            if not isinstance(raw[spelled[-1]], dict):
                raw[spelled[-1]] = {}  # (headers that are not an object are not read at all)
            logged = raw[spelled[-1]]
            for k in [k for k in logged if str(k).lower() == OWNER_HEADERS["org"]]:
                del logged[k]
            return logged
    raw["request_headers"] = {}
    return raw["request_headers"]


class Intake:
    """Copies in, rows out: `offer` (any thread; never blocks), `stats`, `close`. One thread judges."""

    def __init__(self, collector, *, window: float = WINDOW, queue_size: int = QUEUE_SIZE,
                 max_bytes: int = MAX_BYTES, hmac_key: bytes | None = None, prices: str | None = None,
                 otel: str | None = None):
        """collector: the collect process's own (prefixwise.collector.Collector): rows go to its ledger, and a
        conversation's state is the one its edges' records build. hmac_key: as the edges hash (None: from
        PREFIXWISE_HMAC_KEY, as every edge reads it). otel: a span per copy (prefixwise.otel: genai or cause; None:
        PREFIXWISE_OTEL), in the gateway's trace when the copy carries its traceparent."""
        self.window, self.queue_size, self.max_bytes = max(0.0, window), max(1, queue_size), max(1, max_bytes)
        proxy = pipeline(collector=collector, hmac_key=hmac_key, prices=prices,
                         otel=otel if otel is not None else os.environ.get("PREFIXWISE_OTEL") or "")
        proxy.edge = EDGE
        self.spans = proxy.spans  # None when OpenTelemetry export is off
        self._replay = Replay(proxy, shared=True, on_done=self._let_go)  # the judging thread's alone
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._lock = threading.Lock()  # guards the counts; a copy is queued under it
        # held: copies taken in and not yet let go (queued, in the window, or being judged), and their bytes:
        # raised when a copy is taken in, lowered when the replay lets it go, both under the lock
        self._counts = {"received": 0, "rejected": 0, "dropped": 0, "held": 0, "held_bytes": 0}
        self._judged = {"imported": 0, "failed": 0, "late": 0, "unrecorded": 0}  # the replay's, as the judging thread last left them
        self._stop = threading.Event()  # no more copies taken; those held are judged
        self._abandon = threading.Event()  # close() stopped waiting: judge nothing more
        self._warned: set[str] = set()
        self._thread = threading.Thread(target=self._run, name="prefixwise-intake", daemon=True)
        self._thread.start()

    # -- the sender's side (HTTP handler threads) ----------------------------------------------------------

    def offer(self, copies: list, bound: str | None = None) -> dict:
        """Queue each copy that is one and fits; drop and count the rest. A copy's size, for the byte bound, is
        its own compact JSON. Returns {"queued", "dropped", "rejected"}. Never blocks. bound: the org the sender's
        key is bound to (bind_org first): those copies' conversations are that org's own."""
        from .proxy import ORG_BOUND_KEY

        entries = [_read(raw) for raw in copies]
        if bound is not None:
            for entry in entries:
                if entry is not None:
                    entry["headers"][ORG_BOUND_KEY] = bound
        valid = [(e, raw) for e, raw in zip(entries, copies) if e is not None]
        for entry, raw in valid:
            entry["size"] = len(json.dumps(raw, separators=(",", ":"), default=str))  # ASCII: chars are bytes
        out = {"queued": 0, "dropped": 0, "rejected": len(entries) - len(valid)}
        hold_until = time.monotonic() + self.window
        with self._lock:
            c = self._counts
            for entry, _ in valid:
                if (self._stop.is_set() or c["held"] >= self.queue_size
                        or c["held_bytes"] + entry["size"] > self.max_bytes):
                    out["dropped"] += 1
                    continue
                c["held"] += 1
                c["held_bytes"] += entry["size"]
                self._queue.put((entry, hold_until))  # under the lock: the judging thread ends only when, under
                out["queued"] += 1                     # it, it finds nothing queued and no more coming
            c["received"] += len(copies)
            c["rejected"] += out["rejected"]
            c["dropped"] += out["dropped"]
        if out["dropped"]:
            self._warn("full", "the copy intake is full: copies are being dropped (counted in /health)")
        return out

    def stats(self) -> dict:
        """received, rejected, dropped, held (copies taken in, not yet let go: queued, in the window or being
        judged), held_bytes, judged (rows written with a verdict), failed (a body the pipeline could not read, an
        error status, a row not written: error statuses are rows too), late (judged after a later call: arrived
        after the window), window_seconds."""
        with self._lock:
            return {**self._counts, "judged": self._judged["imported"], "failed": self._judged["failed"],
                    "late": self._judged["late"], "unrecorded": self._judged["unrecorded"],
                    "window_seconds": self.window}

    def close(self, timeout: float = 5.0) -> None:
        """Stop taking copies and judge those held, for at most `timeout` seconds; then judge nothing more (the
        call being judged finishes), let the rest go and return, so the ledger can be closed after."""
        self._stop.set()
        self._thread.join(timeout)
        if self._thread.is_alive():
            self._abandon.set()
            self._thread.join()

    def _let_go(self, entry: dict) -> None:
        with self._lock:
            self._counts["held"] -= 1
            self._counts["held_bytes"] -= entry["size"]

    def _warn(self, kind: str, message: str) -> None:
        if kind not in self._warned:
            self._warned.add(kind)
            print(f"prefixwise: {message}", file=sys.stderr, flush=True)

    # -- the judging thread ---------------------------------------------------------------------------------

    def _run(self) -> None:
        replay = self._replay
        try:
            while not self._abandon.is_set():
                stopping = self._stop.is_set()
                try:
                    try:  # every copy waiting: the first waited for a moment, the rest taken as they are
                        item = self._queue.get_nowait() if stopping else self._queue.get(timeout=POLL_SECONDS)
                        while True:
                            replay.add(item[0], hold_until=item[1])
                            item = self._queue.get_nowait()
                    except queue.Empty:
                        pass
                    replay.run(until=None if stopping else time.monotonic(), stop=self._abandon.is_set)
                except Exception as exc:  # noqa: BLE001 - never let one copy stop the intake
                    self._warn("error", f"a copy could not be judged ({type(exc).__name__}); later copies still are")
                with self._lock:
                    self._judged = {k: replay.stats[k] for k in self._judged}
                    if stopping and self._queue.empty():  # (no copy is queued once stopping is seen under the lock)
                        return
        finally:
            replay.close()
