"""The copy intake across worker processes: `prefixwise collect --intake-workers N` (PREFIXWISE_INTAKE_WORKERS).

One process keeps up with about 1,100 copies a second on one core (HTTP included, 2026-12-12). Most of a copy's
cost is the edge's work, reading the request and fingerprinting it (about 80%), not the collector's verdict, so
beyond one core the work is split as a fleet of edges splits it (2 workers on 2 cores kept up with 1,300 a second,
3 on 3 with 1,800: the collector's own process is then the limit):

- the collector's process takes the copies (HTTP), checks each is one, and hands it to a worker chosen by its
  conversation (`partition_key`: the session it names, else its opening message), so a conversation's copies are
  always judged in order, by one worker;
- each worker is a process running the one-process intake (prefixwise.intake.Intake: the window, the order of the
  calls' own times, the proxy's prepare and finalize) with a collector that is a `RemoteCollector`: the turn
  records it builds are sent back to the collector's process;
- the collector's process classifies the records and writes the ledger (`Collector.ingest_many`), as it does for
  any edge's.

Every hop is bounded and never waits: a worker with `queue_size / N` copies outstanding takes no more (the copy is
dropped and counted), as does a worker's own intake, and a worker whose records cannot be handed back drops them
and counts them. What one worker knows about other conversations' calls (a prefix another session wrote, a request
sent while another with its prefix was in flight) is that worker's own, as for each edge of a fleet.
"""

from __future__ import annotations

import multiprocessing
import os
import queue
import sys
import threading
import time
import zlib

from .gateway_import import HEADER_KEYS, _get, _json
from .intake import Intake, copy_entry

SESSION_HEADERS = ("x-prefixwise-session-id", "x-session-id", "session-id", "thread-id", "x-claude-code-session-id")
REQUEST_KEYS = ("request", "request_body", "body")
STATS_SECONDS = 0.2
INBOX = 256  # offers waiting for a worker (each a list of copies; the copies are bounded per worker below)
OUTBOX = 256  # record batches waiting for the collector's process


def workers_from(value) -> int:
    """A worker count: an integer, at least 1. Raises ValueError."""
    n = int(value)
    if n < 1:
        raise ValueError(f"intake workers must be at least 1, not {n}")
    return n


def intake_for(collector, workers: int = 1, **kw):
    """The intake `prefixwise collect` runs: the one-process one, or a pool of `workers` processes."""
    return Intake(collector, **kw) if workers <= 1 else IntakePool(collector, workers=workers, **kw)


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict) and isinstance(b.get("text"), str))
    return ""


def partition_key(raw: dict) -> str:
    """Which conversation a copy belongs to, as far as the copy says it without being judged: the session its
    headers or fields name, else its body's own (session_id, the metadata's user_id, user), else the text of its
    opening message (which every later turn of the conversation sends again; cache markers are not text)."""
    headers = _get(raw, HEADER_KEYS)
    if isinstance(headers, dict):
        lowered = {str(k).lower(): v for k, v in headers.items()}
        for name in SESSION_HEADERS:
            v = lowered.get(name)
            if isinstance(v, str) and v:
                return "h:" + v
    if isinstance(raw.get("session_id"), str) and raw["session_id"]:
        return "h:" + raw["session_id"]
    body = _json(_get(raw, REQUEST_KEYS))
    if not isinstance(body, dict):
        return ""
    for v in (body.get("session_id"), (body.get("metadata") or {}).get("user_id")
              if isinstance(body.get("metadata"), dict) else None, body.get("user")):
        if isinstance(v, str) and v:
            return "b:" + v
    items = body.get("messages") or body.get("input") or body.get("contents")
    if isinstance(items, list) and items and isinstance(items[0], dict):
        first = items[0]
        return "o:" + _text(first.get("content", first.get("parts")))[:1024]
    if isinstance(items, str):
        return "o:" + items[:1024]
    return ""


class _QueueBackend:
    """A worker's records, back to the collector's process (transport.Sender's backend)."""

    def __init__(self, outbox):
        self.outbox = outbox

    @property
    def name(self) -> str:
        return "the collector's process"

    def deliver(self, batch: list[dict]) -> dict:
        from .transport import Retry
        try:
            self.outbox.put(("records", batch), timeout=1.0)
        except queue.Full:
            raise Retry("the collector's process is behind") from None
        return {"accepted": len(batch), "duplicates": 0, "rejected": []}


class _Timed:
    """A worker's sender, with each record's row time (the replay's `at`) carried beside it as `_at`, taken off
    again in the collector's process (Collector.ingest_many's `at`)."""

    def __init__(self, sender):
        self.sender, self.at = sender, None

    def send(self, record: dict) -> bool:
        if self.at is not None:
            record["_at"] = self.at
        return self.sender.send(record)

    def __getattr__(self, name):
        return getattr(self.sender, name)


def _pool_collector(sender, prices):
    """A RemoteCollector that takes the row time a replay passes (`at`) and sends it with the record."""
    from .transport import RemoteCollector

    class PoolCollector(RemoteCollector):
        def ingest(self, rec, at=None):
            self.sender.at = at
            return super().ingest(rec)

        def ingest_failure(self, rec, at=None):
            self.sender.at = at
            return super().ingest_failure(rec)

    return PoolCollector(_Timed(sender), prices)


def _work(index: int, inbox, outbox, options: dict) -> None:
    """A worker process: the one-process intake, its records sent back to the collector's process."""
    from .pricing import PriceTable
    from .transport import Sender
    sender = Sender(_QueueBackend(outbox), batch_size=200, flush_seconds=0.05, max_attempts=3)
    remote = _pool_collector(sender, PriceTable.load(options.get("prices")))
    intake = Intake(remote, window=options["window"], queue_size=options["queue_size"],
                    max_bytes=options["max_bytes"], hmac_key=options["hmac_key"], prices=options.get("prices"),
                    otel="")

    def report(kind="stats"):
        try:
            outbox.put((kind, index, intake.stats(), sender.stats()), timeout=1.0)
        except queue.Full:
            pass

    last = 0.0
    while True:
        try:
            item = inbox.get(timeout=STATS_SECONDS)
        except queue.Empty:
            item = []
        if item is None:
            break
        if item:
            intake.offer(item)
        if time.monotonic() - last >= STATS_SECONDS:
            report()
            last = time.monotonic()
    intake.close(options["close_timeout"])
    sender.close(options["close_timeout"])
    report("bye")


class IntakePool:
    """The copy intake across `workers` processes; `offer`, `stats` and `close` as prefixwise.intake.Intake's.
    `spans` is None: a span per copy (--otel) is the one-process intake's only."""

    spans = None

    def __init__(self, collector, *, workers: int, window: float | None = None, queue_size: int | None = None,
                 max_bytes: int | None = None, hmac_key: bytes | None = None, prices: str | None = None,
                 otel: str | None = None, close_timeout: float = 5.0):
        from . import intake as one
        if otel:
            raise ValueError("a span per copy (--otel) needs one intake process: leave out --intake-workers")
        self.collector, self.workers = collector, workers_from(workers)
        self.window = max(0.0, one.WINDOW if window is None else window)
        total = max(1, one.QUEUE_SIZE if queue_size is None else queue_size)
        self.per_worker = max(1, total // self.workers)
        if hmac_key is None:
            key = os.environ.get("PREFIXWISE_HMAC_KEY")
            hmac_key = key.encode() if key else None
        options = {"window": self.window, "queue_size": self.per_worker,
                   "max_bytes": max(1, (one.MAX_BYTES if max_bytes is None else max_bytes) // self.workers),
                   "hmac_key": hmac_key, "prices": prices, "close_timeout": close_timeout}
        ctx = multiprocessing.get_context("spawn")  # (no fork of a process with threads)
        self._outbox = ctx.Queue(OUTBOX)
        self._inboxes = [ctx.Queue(INBOX) for _ in range(self.workers)]
        self._procs = [ctx.Process(target=_work, args=(i, self._inboxes[i], self._outbox, options),
                                   name=f"prefixwise-intake-{i}", daemon=True) for i in range(self.workers)]
        for p in self._procs:
            p.start()
        self._lock = threading.Lock()
        self._counts = {"received": 0, "rejected": 0, "dropped": 0}
        self._handed = [0] * self.workers  # copies handed to each worker
        self._worker = [({}, {}) for _ in range(self.workers)]  # each worker's last (intake stats, sender stats)
        self._ingested = 0  # records written here
        self._errors = 0
        self._bye: set[int] = set()
        self._stop = threading.Event()
        self._closed = False
        self._warned: set[str] = set()
        self._drain = threading.Thread(target=self._run, name="prefixwise-intake-records", daemon=True)
        self._drain.start()

    # -- the sender's side --------------------------------------------------------------------------------

    def _outstanding(self, i: int) -> int:
        """Copies handed to worker i and not yet judged, failed or dropped there (as it last said: never less)."""
        s = self._worker[i][0]
        return self._handed[i] - s.get("judged", 0) - s.get("failed", 0) - s.get("dropped", 0) - s.get("rejected", 0)

    def offer(self, copies: list) -> dict:
        """Hand each copy that is one to its conversation's worker; drop and count those that do not fit. Never
        blocks."""
        out = {"queued": 0, "dropped": 0, "rejected": 0}
        batches: list[list] = [[] for _ in range(self.workers)]
        with self._lock:
            for raw in copies:
                if not isinstance(raw, dict) or copy_entry(raw) is None:
                    out["rejected"] += 1
                    continue
                i = zlib.crc32(partition_key(raw).encode("utf-8", "surrogatepass")) % self.workers
                if self._closed or self._outstanding(i) + len(batches[i]) >= self.per_worker:
                    out["dropped"] += 1
                    continue
                batches[i].append(raw)
            for i, batch in enumerate(batches):
                if not batch:
                    continue
                try:
                    self._inboxes[i].put_nowait(batch)
                except queue.Full:
                    out["dropped"] += len(batch)
                    continue
                self._handed[i] += len(batch)
                out["queued"] += len(batch)
            self._counts["received"] += len(copies)
            self._counts["rejected"] += out["rejected"]
            self._counts["dropped"] += out["dropped"]
        if out["dropped"]:
            self._warn("full", "the copy intake is full: copies are being dropped (counted in /health)")
        return out

    def stats(self) -> dict:
        """As Intake.stats, over the workers, with `workers`. held: copies handed on and not yet written here."""
        with self._lock:
            w = [s for s, _ in self._worker]
            senders = [s for _, s in self._worker]
            sent_back = sum(s.get("sent", 0) for s in senders)
            pending = sum(max(0, s.get("queued", 0) - s.get("sent", 0) - s.get("dropped", 0) - s.get("rejected", 0))
                          for s in senders)
            in_transit = sum(self._handed) - sum(s.get("received", 0) for s in w)
            return {"received": self._counts["received"], "rejected": self._counts["rejected"],
                    "dropped": self._counts["dropped"] + sum(s.get("dropped", 0) for s in w)
                    + sum(s.get("dropped", 0) for s in senders),
                    "held": in_transit + sum(s.get("held", 0) for s in w) + pending
                    + max(0, sent_back - self._ingested),
                    "held_bytes": sum(s.get("held_bytes", 0) for s in w),
                    "judged": sum(s.get("judged", 0) for s in w), "failed": sum(s.get("failed", 0) for s in w),
                    "late": sum(s.get("late", 0) for s in w), "window_seconds": self.window,
                    "workers": self.workers, "errors": self._errors}

    def close(self, timeout: float = 5.0) -> None:
        """Stop taking copies; each worker judges what it holds (for at most `timeout`) and sends it back; then
        the workers end."""
        with self._lock:
            self._closed = True
        end = time.monotonic() + timeout + 2.0
        for inbox in self._inboxes:
            try:
                inbox.put(None, timeout=max(0.1, end - time.monotonic()))
            except queue.Full:
                pass
        while len(self._bye) < self.workers and time.monotonic() < end and self._drain.is_alive():
            time.sleep(0.02)
        self._stop.set()
        self._drain.join(max(0.1, end - time.monotonic()))
        for p in self._procs:
            p.join(max(0.1, end - time.monotonic()))
            if p.is_alive():
                p.terminate()
                p.join(1.0)

    def _warn(self, kind: str, message: str) -> None:
        if kind not in self._warned:
            self._warned.add(kind)
            print(f"prefixwise: {message}", file=sys.stderr, flush=True)

    # -- the collector's side: records from the workers ------------------------------------------------------

    def _run(self) -> None:
        while not (self._stop.is_set() and self._outbox.empty()):
            try:
                kind, *rest = self._outbox.get(timeout=0.05)
            except queue.Empty:
                continue
            except (EOFError, OSError):
                return
            if kind == "records":
                (batch,) = rest
                times = [r.pop("_at", None) if isinstance(r, dict) else None for r in batch]
                try:
                    self.collector.ingest_many(batch, at=times)
                except Exception as exc:  # noqa: BLE001 - a ledger that refused: counted, the intake goes on
                    with self._lock:
                        self._errors += len(batch)
                    self._warn("ingest", f"copies' records not written ({type(exc).__name__}: {exc})")
                with self._lock:
                    self._ingested += len(batch)
            else:
                index, istats, sstats = rest
                with self._lock:
                    self._worker[index] = (istats, sstats)
                    if kind == "bye":
                        self._bye.add(index)


__all__ = ["IntakePool", "intake_for", "partition_key", "workers_from"]
