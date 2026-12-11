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

- the queue is bounded (QUEUE_SIZE copies, MAX_BYTES of request bytes, held copies included); a copy that does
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
  Anthropic message threads are kept as on any edge (SECURITY.md).

The same X-Prefixwise-Token as the rest of the API. Copies sent twice are judged twice: unlike a log file, nothing
here can tell a retry from a second identical call.
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time

from . import __version__
from .gateway_import import Replay, entry_of, pipeline

PATH = "/api/v1/copies"
EDGE = f"prefixwise-intake/{__version__}"  # the edge a copy's row is recorded as (GLOSSARY.md: Edge, Intake)
WINDOW = float(os.environ.get("PREFIXWISE_INTAKE_WINDOW", "2"))  # seconds each copy is held for the others to come
QUEUE_SIZE = int(os.environ.get("PREFIXWISE_INTAKE_COPIES", "1000"))  # copies held at once, judged or waiting
MAX_BYTES = int(os.environ.get("PREFIXWISE_INTAKE_BYTES", str(256 * 1024 * 1024)))  # their request bytes
POLL_SECONDS = 0.05


def parse_copies(data: bytes) -> list:
    """The copies in a request body: a JSON array, one JSON object, or NDJSON. Raises ValueError."""
    text = data.decode("utf-8").strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except ValueError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]  # NDJSON (raises if not)
    return parsed if isinstance(parsed, list) else [parsed]


class Intake:
    """Copies in, rows out: `offer` (any thread; never blocks), `stats`, `close`. One thread judges."""

    def __init__(self, collector, *, window: float = WINDOW, queue_size: int = QUEUE_SIZE,
                 max_bytes: int = MAX_BYTES, hmac_key: bytes | None = None, prices: str | None = None):
        """collector: the collect process's own (prefixwise.collector.Collector): rows go to its ledger, and a
        conversation's state is the one its edges' records build. hmac_key: as the edges hash (None: from
        PREFIXWISE_HMAC_KEY, as every edge reads it)."""
        self.window, self.queue_size, self.max_bytes = max(0.0, window), max(1, queue_size), max(1, max_bytes)
        proxy = pipeline(collector=collector, hmac_key=hmac_key, prices=prices)
        proxy.edge = EDGE
        self._replay = Replay(proxy, shared=True)
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._lock = threading.Lock()
        # held: copies taken in and not yet recorded (queued, or in the window); their bytes likewise
        self._counts = {"received": 0, "rejected": 0, "dropped": 0, "held": 0, "held_bytes": 0}
        self._stop = threading.Event()
        self._warned = False
        self._thread = threading.Thread(target=self._run, name="prefixwise-intake", daemon=True)
        self._thread.start()

    # -- the sender's side (HTTP handler threads) ----------------------------------------------------------

    def offer(self, copies: list, size: int = 0) -> dict:
        """Queue each copy that is one and fits; drop and count the rest. `size`: the request's bytes, shared
        among its copies for the byte bound. Returns {"queued", "dropped", "rejected"}. Never blocks."""
        each = size // len(copies) if copies else 0
        out = {"queued": 0, "dropped": 0, "rejected": 0}
        arrived = time.monotonic()
        for raw in copies:
            entry = entry_of(raw, "copy")
            if entry is None:
                out["rejected"] += 1
                continue
            entry["size"] = each
            with self._lock:
                c = self._counts
                fits = (not self._stop.is_set() and c["held"] < self.queue_size
                        and c["held_bytes"] + each <= self.max_bytes)
                if fits:
                    c["held"] += 1
                    c["held_bytes"] += each
            if not fits:
                out["dropped"] += 1
                continue
            self._queue.put((entry, arrived + self.window))
            out["queued"] += 1
        with self._lock:
            self._counts["received"] += len(copies)
            self._counts["rejected"] += out["rejected"]
            self._counts["dropped"] += out["dropped"]
        if out["dropped"] and not self._warned:
            self._warned = True
            print("prefixwise: the copy intake is full: copies are being dropped (counted in /health)",
                  file=sys.stderr, flush=True)
        return out

    def stats(self) -> dict:
        """received, rejected, dropped, held (copies not yet recorded), held_bytes, judged (rows written with a
        verdict), failed (a body the pipeline could not read, an error status, a row not written: error
        statuses are rows too), late (judged after a later call: arrived after the window)."""
        r = self._replay.stats
        with self._lock:
            return {**self._counts, "judged": r["imported"], "failed": r["failed"], "late": r["late"],
                    "window_seconds": self.window}

    def close(self, timeout: float = 5.0) -> None:
        """Stop taking copies; judge those held (for at most `timeout` seconds), then stop."""
        self._stop.set()
        self._thread.join(timeout)

    # -- the judging thread ---------------------------------------------------------------------------------

    def _run(self) -> None:
        replay = self._replay
        try:
            while True:
                stopping = self._stop.is_set()
                try:  # every copy waiting: the first waited for a moment, the rest taken as they are
                    item = self._queue.get_nowait() if stopping else self._queue.get(timeout=POLL_SECONDS)
                    while True:
                        replay.add(item[0], hold_until=item[1])
                        item = self._queue.get_nowait()
                except queue.Empty:
                    pass
                before = (replay.stats["held"], replay.stats["held_bytes"])
                try:
                    replay.run(until=None if stopping else time.monotonic())
                except Exception as exc:  # noqa: BLE001 - never let one copy stop the intake
                    print(f"prefixwise: a copy could not be judged ({type(exc).__name__})", file=sys.stderr)
                after = (replay.stats["held"], replay.stats["held_bytes"])
                with self._lock:
                    self._counts["held"] -= before[0] - after[0]
                    self._counts["held_bytes"] -= before[1] - after[1]
                if stopping and self._queue.empty():
                    return
        finally:
            replay.close()
