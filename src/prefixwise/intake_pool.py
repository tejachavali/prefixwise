"""The copy intake across worker processes: `prefixwise collect --intake-workers N` (PREFIXWISE_INTAKE_WORKERS).

One process keeps up with about 1,100 copies a second on one core (HTTP included, 2026-12-12). Most of a copy's
cost is the edge's work, reading the request and fingerprinting it (about 80%), not the collector's verdict, so
beyond one core the work is split as a fleet of edges splits it (2 workers on 2 cores kept up with 1,300 a second,
3 on 3 with 1,800: the collector's own process is then the limit):

- the collector's process takes the copies (HTTP) and hands each to a worker chosen by the session its gateway
  named (`Partitioner`: a header or the copy's own field, never the body), so a conversation's copies are always
  judged in order, by one worker, which also checks each is a copy. Copies that name no session all go to one
  worker: a gateway that wants them spread sends a session id with every copy. The credential check and an
  org-bound key's binding (prefixwise.auth, intake.bind_org) run there too, before any copy is handed to a worker;
  the bound org travels beside the copies, never read from them, and each worker keeps its orgs' conversations
  apart;
- each worker is a process running the one-process intake (prefixwise.intake.Intake: the window, the order of the
  calls' own times, the proxy's prepare and finalize) with a collector that is a `RemoteCollector`: the turn
  records it builds are sent back to the collector's process;
- the collector's process classifies the records and writes the ledger (`Collector.ingest_many`), as it does for
  any edge's.

A worker that dies (killed, out of memory) is started again within a quarter of a second; the copies it held are
counted lost (`/health` intake.lost, intake.restarts). Every hop is bounded and never waits: a worker with `queue_size / N` copies outstanding takes no more (the copy is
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

from .gateway_import import HEADER_KEYS, _get
from .intake import Intake

# The session headers in the order the proxy prefers them (proxy._prepare), so a copy goes to the worker that holds
# the session the proxy will name: a conversation's ids first, the client's generic x-session-id last.
SESSION_HEADERS = ("x-prefixwise-session-id", "thread-id", "session-id", "x-claude-code-session-id",
                   "x-openhands-root-session-id", "x-session-id")
WATCH_SECONDS = 0.25  # how often the workers are checked for life
BACKOFF_SECONDS = 0.25  # the first wait before a dead worker is started again; doubled after each failure in a row
BACKOFF_MAX = 30.0
DEGRADED_AFTER = 3  # failures in a row of one worker that mark the intake degraded in /health
STABLE_SECONDS = 10.0  # a worker up this long has stopped failing: its failures in a row end
RECENT_SECONDS = 300.0  # restarts within this long ...
RECENT_RESTARTS = 3  # ... this many of them mark the intake degraded, however long each run lasted
FOLD_SECONDS = 60.0  # a start that ended this long ago, with every copy it took accounted for, joins the totals
FOLD_MAX_SECONDS = 600.0  # ... and one that ended this long ago joins them whatever it still holds (counted lost)
FOLDED_OPEN = 1000  # folded starts still waiting for records, remembered (their late records are still counted)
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


def _session(raw: dict) -> str | None:
    """The session a copy names in its headers or its own fields, without reading its body."""
    headers = _get(raw, HEADER_KEYS)
    if isinstance(headers, dict):
        lowered = {str(k).lower(): v for k, v in headers.items()}
        for name in SESSION_HEADERS:
            v = lowered.get(name)
            if isinstance(v, str) and v:
                return v
    v = raw.get("session_id")
    return v if isinstance(v, str) and v else None


FIXED = 0  # the worker that judges every copy whose gateway named no session


def partition_key(raw: dict) -> str:
    """The session a copy's gateway named (a header, or the copy's own `session_id`), as "h:<id>"; "" when none.
    The body is never read here."""
    session = _session(raw)
    return "h:" + session if session is not None else ""


class Partitioner:
    """Which worker judges a copy. A copy whose gateway named a session goes to that session's worker, so its
    conversation is judged in order by one worker. A copy that names none goes to one fixed worker: nothing cheap
    and sure says which conversation it is (a client that trims its history changes even its first message, a
    Responses turn carries only its new items), and a conversation split across workers would be judged wrong. So
    a gateway that wants its copies spread over the workers sends a session id with every copy. The body is never
    read here (this runs in the collector's process, under its intake's lock)."""

    def __init__(self, workers: int):
        self.workers = workers

    def worker(self, raw: dict) -> int:
        session = _session(raw)
        if session is None:
            return FIXED
        return zlib.crc32(session.encode("utf-8", "surrogatepass")) % self.workers


class _QueueBackend:
    """A worker's records, back to the collector's process (transport.Sender's backend), with which worker and
    which start of it sent them (each copy is counted for the start that took it)."""

    def __init__(self, outbox, index: int = 0, gen: int = 0):
        self.outbox, self.index, self.gen = outbox, index, gen

    @property
    def name(self) -> str:
        return "the collector's process"

    def deliver(self, batch: list[dict]) -> dict:
        from .transport import Retry
        try:
            self.outbox.put(("records", self.index, self.gen, batch), timeout=1.0)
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


def _work(index: int, gen: int, inbox, outbox, options: dict) -> None:
    """A worker process (`gen`: which start of worker `index` this is; its messages carry it): the one-process
    intake, its records sent back to the collector's process. An error that ends it is reported first: its class for
    /health, its message for stderr."""
    try:
        _serve(index, gen, inbox, outbox, options)
    except Exception as exc:  # reported to the collector's process, which prints it once: no traceback per retry
        try:
            outbox.put(("error", index, gen, type(exc).__name__, f"{type(exc).__name__}: {exc}"[:300]), timeout=1.0)
        except Exception:  # noqa: BLE001 - nothing more to say
            pass
        raise SystemExit(1) from None


def _serve(index: int, gen: int, inbox, outbox, options: dict) -> None:
    if index in options.get("fail_at_start", ()):  # (tests: a worker that cannot start)
        raise RuntimeError("fails at start (a test)")
    die_after = options.get("die_after", {}).get(index)  # (tests: a worker that dies soon after it starts working)
    began = time.monotonic()
    from .pricing import PriceTable
    from .transport import Sender
    sender = Sender(_QueueBackend(outbox, index, gen), batch_size=200, flush_seconds=0.05, max_attempts=3)
    remote = _pool_collector(sender, PriceTable.load(options.get("prices")))
    intake = Intake(remote, window=options["window"], queue_size=options["queue_size"],
                    max_bytes=options["max_bytes"], hmac_key=options["hmac_key"], prices=options.get("prices"),
                    otel="")

    def report(kind="stats"):
        try:
            outbox.put((kind, index, gen, intake.stats(), sender.stats()), timeout=1.0)
        except queue.Full:
            pass

    last, warned = 0.0, False
    while True:
        if die_after is not None and time.monotonic() - began > die_after:
            os._exit(1)
        try:
            item = inbox.get(timeout=STATS_SECONDS)
        except queue.Empty:
            item = ([], None)
        if item is None:
            break
        batch, bound = item
        if batch:
            try:
                intake.offer(batch, bound=bound)
            except Exception as exc:  # noqa: BLE001 - copies that break the reader are refused there; never fatal
                if not warned:
                    warned = True
                    print(f"prefixwise: intake worker {index}: copies not taken ({type(exc).__name__})",
                          file=sys.stderr, flush=True)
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
                 otel: str | None = None, close_timeout: float = 5.0, _fail_at_start: set | None = None,
                 _die_after: dict | None = None):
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
                   "hmac_key": hmac_key, "prices": prices, "close_timeout": close_timeout,
                   "fail_at_start": set(_fail_at_start or ()), "die_after": dict(_die_after or {})}
        self._ctx = multiprocessing.get_context("spawn")  # (no fork of a process with threads)
        self._options = options
        self._outbox = self._ctx.Queue(OUTBOX)
        self._inboxes: list = [None] * self.workers
        self._procs: list = [None] * self.workers
        # Each worker's life, for /health and for its restarts: state (starting, running, restarting), how often it
        # was started again, failures in a row (a death within STABLE_SECONDS of its start counts), its last error
        # (the exception's class, or its exit code: /health is not behind the token), when it started, when it may
        # be started again, and the error its current start reported. `_gen`: which start of each worker is
        # current; messages from an earlier one are not counted.
        self._life = [{"state": "starting", "restarts": 0, "failures": 0, "last_error": None, "retry_at": 0.0,
                       "started_at": 0.0, "reported": None, "reported_text": None, "recent": []}
                      for _ in range(self.workers)]
        self._gen = [0] * self.workers
        # What each start of each worker did, by (worker, start): copies handed to it; rows written here from its
        # records (and of those, failures), its records refused here or not written; and its own last counts (its
        # intake's and its sender's). Every copy handed to a start ends as one row, or one of its own refusals or
        # drops, or is still held (a start running) or lost (a start that ended). `_totals`: starts folded in.
        self._starts: dict = {}
        self._totals = {"judged": 0, "failed": 0, "dropped": 0, "rejected": 0, "late": 0, "errors": 0, "lost": 0}
        # Folded starts that still held copies when they were folded (counted lost): how many, so a record of theirs
        # that comes later is counted as a row and no longer lost.
        self._folded_open: dict = {}
        self._counts = {"received": 0, "rejected": 0, "dropped": 0, "restarts": 0}
        self._lock = threading.Lock()
        for i in range(self.workers):
            self._start(i)
        self._partitioner = Partitioner(self.workers)
        self._bye: set[int] = set()
        self._stop = threading.Event()
        self._closed = False
        self._warned: set[str] = set()
        self._drain = threading.Thread(target=self._run, name="prefixwise-intake-records", daemon=True)
        self._drain.start()

    def _start(self, i: int) -> None:
        """Worker i, with a new inbox. The inbox's feeder never holds up this process's exit: a worker that died
        with its pipe full would otherwise hang it (what was in it is counted lost)."""
        inbox = self._ctx.Queue(INBOX)
        inbox.cancel_join_thread()
        self._gen[i] += 1
        self._starts[(i, self._gen[i])] = {"handed": 0, "rows": 0, "failure_rows": 0, "refused": 0, "errors": 0,
                                            "intake": {}, "sender": {}, "ended_at": None}
        life = self._life[i]
        life["started_at"], life["reported"], life["reported_text"] = time.monotonic(), None, None
        proc = self._ctx.Process(target=_work, args=(i, self._gen[i], inbox, self._outbox, self._options),
                                 name=f"prefixwise-intake-{i}", daemon=True)
        proc.start()
        self._inboxes[i], self._procs[i] = inbox, proc

    def _replace_dead(self) -> None:
        """A worker that died (killed, out of memory, an error as it started) is started again, after a wait that
        doubles with each failure in a row (BACKOFF_SECONDS up to BACKOFF_MAX); the copies it held are counted lost.
        Meanwhile its copies are dropped and counted. Each new error is printed once."""
        if self._closed:
            return
        now = time.monotonic()
        for i, proc in enumerate(self._procs):
            life = self._life[i]
            if life["state"] == "restarting":
                if now < life["retry_at"]:
                    continue
                with self._lock:
                    if self._closed:
                        return
                    old = self._inboxes[i]
                    self._start(i)
                    life["state"] = "starting"
                    life["restarts"] += 1
                    life["recent"] = [t for t in life["recent"] if now - t < RECENT_SECONDS] + [now]
                    self._counts["restarts"] += 1
                try:
                    old.close()
                except (OSError, ValueError):
                    pass
                continue
            if proc.is_alive():
                continue
            with self._lock:
                if self._closed:
                    return
                start = self._starts[(i, self._gen[i])]
                start["ended_at"] = now
                lost = _open(start)  # (as it stands: its records still on their way here are still counted)
                # (up less than STABLE_SECONDS: one more failure in a row; up longer: the first of a new streak)
                stable = now - life["started_at"] >= STABLE_SECONDS
                life["failures"] = 1 if stable else life["failures"] + 1
                life["last_error"] = life["reported"] or f"exit code {proc.exitcode}"
                wait = min(BACKOFF_MAX, BACKOFF_SECONDS * 2 ** (life["failures"] - 1))
                life["state"], life["retry_at"] = "restarting", now + wait
                error = life["reported_text"] or life["last_error"]
            self._warn(f"died-{i}-{error}", f"intake worker {i} ended ({error}); starting it again in {wait:g} s "
                                            f"(and after each failure in a row, twice as long, up to {BACKOFF_MAX:g} "
                                            f"s); about {lost} copies it held are lost (/health: intake.workers, "
                                            "intake.lost)")
        self._fold(now)

    def _fold(self, now: float) -> None:
        """A start joins the totals once it ended FOLD_SECONDS ago with every copy it took accounted for (a row, a
        refusal or a drop), or once it ended FOLD_MAX_SECONDS ago whatever it still holds: that is counted lost,
        and a record of it that comes later still counts (`_late_rows`)."""
        with self._lock:
            for key, start in list(self._starts.items()):
                if start["ended_at"] is None:
                    continue
                age, still_open = now - start["ended_at"], _open(start)
                if not (age >= FOLD_MAX_SECONDS or (age >= FOLD_SECONDS and still_open == 0)):
                    continue
                if still_open:
                    self._folded_open[key] = still_open
                    while len(self._folded_open) > FOLDED_OPEN:
                        self._folded_open.pop(next(iter(self._folded_open)))
                t, (judged, failed, dropped, rejected, late, errors) = self._totals, _figures(start)
                t["judged"] += judged
                t["failed"] += failed
                t["dropped"] += dropped
                t["rejected"] += rejected
                t["late"] += late
                t["errors"] += errors
                t["lost"] += _open(start)
                del self._starts[key]

    # -- the sender's side --------------------------------------------------------------------------------

    def _outstanding(self, i: int) -> int:
        """Copies handed to worker i's current start and not yet a row or a refusal."""
        return _open(self._starts[(i, self._gen[i])])

    def offer(self, copies: list, bound: str | None = None) -> dict:
        """Hand each copy to its conversation's worker; drop and count those that do not fit. Never blocks. A copy
        that is not an object is rejected here; one that is not a copy (no request body, response or start time)
        is rejected by its worker, which reads it (counted in `stats`). bound: as Intake.offer's, the org the
        sender's key is bound to, checked here (the HTTP handler: auth and bind_org) and handed to the worker beside
        the copies, never read from them."""
        out = {"queued": 0, "dropped": 0, "rejected": 0}
        batches: list[list] = [[] for _ in range(self.workers)]
        with self._lock:
            for raw in copies:
                if not isinstance(raw, dict):
                    out["rejected"] += 1
                    continue
                i = self._partitioner.worker(raw)
                life = self._life[i]
                # A worker that is down takes no copies; nor one that has failed twice or more in a row and not yet
                # stayed up STABLE_SECONDS (a crash loop: its copies would only be lost). One started again after a
                # single failure (a kill, out of memory) takes them while it starts.
                down = life["state"] == "restarting" or life["failures"] >= 2
                if self._closed or down or self._outstanding(i) + len(batches[i]) >= self.per_worker:
                    out["dropped"] += 1
                    continue
                batches[i].append(raw)
            for i, batch in enumerate(batches):
                if not batch:
                    continue
                try:
                    self._inboxes[i].put_nowait((batch, bound))
                except queue.Full:
                    out["dropped"] += len(batch)
                    continue
                self._starts[(i, self._gen[i])]["handed"] += len(batch)
                out["queued"] += len(batch)
            self._counts["received"] += len(copies)
            self._counts["rejected"] += out["rejected"]
            self._counts["dropped"] += out["dropped"]
        if out["dropped"]:
            self._warn("full", "the copy intake is full: copies are being dropped (counted in /health)")
        return out

    def stats(self) -> dict:
        """As Intake.stats, over the workers and every start of each. They add up: received = judged + failed +
        dropped + rejected + lost + held. judged and failed are the rows written here (failed also counts copies
        that left no row: a request that could not be prepared); held: copies with a worker that is running, not
        yet a row; lost: those a worker that ended took and never finished. `workers`: each one's life; degraded:
        one failed DEGRADED_AFTER times in a row, or restarted RECENT_RESTARTS times within RECENT_SECONDS."""
        now = time.monotonic()
        with self._lock:
            t = dict(self._totals)
            held = held_bytes = 0
            for (i, gen), start in self._starts.items():
                judged, failed, dropped, rejected, late, errors = _figures(start)
                t["judged"] += judged
                t["failed"] += failed
                t["dropped"] += dropped
                t["rejected"] += rejected
                t["late"] += late
                t["errors"] += errors
                if start["ended_at"] is None and gen == self._gen[i]:
                    held += _open(start)
                    held_bytes += start["intake"].get("held_bytes", 0)
                else:
                    t["lost"] += _open(start)
            workers = [{"id": i, "state": life["state"], "restarts": life["restarts"],
                        "restarts_recent": sum(1 for r in life["recent"] if now - r < RECENT_SECONDS),
                        "failures_in_a_row": life["failures"], "last_error": life["last_error"]}
                       for i, life in enumerate(self._life)]
            return {"received": self._counts["received"], "judged": t["judged"], "failed": t["failed"],
                    "dropped": self._counts["dropped"] + t["dropped"],
                    "rejected": self._counts["rejected"] + t["rejected"],
                    "lost": t["lost"], "held": held, "held_bytes": held_bytes, "late": t["late"],
                    "errors": t["errors"], "restarts": self._counts["restarts"], "window_seconds": self.window,
                    "workers": workers,
                    "degraded": any(w["failures_in_a_row"] >= DEGRADED_AFTER or w["restarts_recent"] >= RECENT_RESTARTS
                                    for w in workers)}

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
        while time.monotonic() < end and self._drain.is_alive() and any(
                i not in self._bye and p.is_alive() for i, p in enumerate(self._procs)):  # (the dead say no goodbye)
            time.sleep(0.02)
        self._stop.set()
        self._drain.join(max(0.1, end - time.monotonic()))
        for p in self._procs:
            p.join(max(0.1, end - time.monotonic()))
            if p.is_alive():
                p.terminate()
                p.join(1.0)

    def _late_rows(self, index: int, gen: int, rows: int, failures: int, refused: int, errors: int) -> None:
        """Records of a start already folded, counted into the totals; what it was counted as losing goes down by as
        many. Caller holds the lock."""
        t = self._totals
        t["judged"] += rows - failures
        t["failed"] += failures
        t["rejected"] += refused
        t["errors"] += errors
        back = min(rows + refused + errors, self._folded_open.get((index, gen), 0))
        if back:
            t["lost"] -= back
            self._folded_open[(index, gen)] -= back
            if not self._folded_open[(index, gen)]:
                del self._folded_open[(index, gen)]

    def _warn(self, kind: str, message: str) -> None:
        if kind not in self._warned:
            self._warned.add(kind)
            print(f"prefixwise: {message}", file=sys.stderr, flush=True)

    # -- the collector's side: records from the workers ------------------------------------------------------

    def _run(self) -> None:
        watched = time.monotonic()
        while not (self._stop.is_set() and self._outbox.empty()):
            if time.monotonic() - watched >= WATCH_SECONDS:
                watched = time.monotonic()
                try:
                    self._replace_dead()
                except Exception as exc:  # noqa: BLE001 - the drain must go on
                    self._warn("restart", f"an intake worker could not be started again ({type(exc).__name__}: {exc})")
            try:
                kind, *rest = self._outbox.get(timeout=0.05)
            except queue.Empty:
                continue
            except (EOFError, OSError):
                return
            if kind == "records":
                index, gen, batch = rest
                times = [r.pop("_at", None) if isinstance(r, dict) else None for r in batch]
                try:
                    out = self.collector.ingest_many(batch, at=times)
                except Exception as exc:  # noqa: BLE001 - a ledger that refused: counted, the intake goes on
                    out = None
                    self._warn("ingest", f"copies' records not written ({type(exc).__name__}: {exc})")
                refused = {r.get("index") for r in out.get("rejected", [])} if out is not None else set()
                failures = sum(1 for n, r in enumerate(batch) if n not in refused and isinstance(r, dict)
                               and (r.get("error") or (r.get("status") or 0) >= 400))
                rows = len(batch) - len(refused) if out is not None else 0
                with self._lock:
                    start = self._starts.get((index, gen))
                    if start is None:  # (a start already folded: its late records still count)
                        self._late_rows(index, gen, rows, failures, len(refused), len(batch) - rows - len(refused))
                        continue
                    if out is None:
                        start["errors"] += len(batch)
                        continue
                    start["refused"] += len(refused)
                    start["rows"] += rows
                    start["failure_rows"] += failures
            elif kind == "error":
                index, gen, kind_of_error, text = rest
                with self._lock:
                    if gen == self._gen[index]:
                        self._life[index]["reported"], self._life[index]["reported_text"] = kind_of_error, text
            else:
                index, gen, istats, sstats = rest
                with self._lock:
                    start = self._starts.get((index, gen))
                    if start is not None:  # (a start's own counts, even after it ended: they only grow)
                        start["intake"], start["sender"] = istats, sstats
                    if gen != self._gen[index]:  # (its life is the current start's)
                        continue
                    life = self._life[index]
                    if life["state"] == "starting":
                        life["state"] = "running"
                    if life["state"] == "running" and time.monotonic() - life["started_at"] >= STABLE_SECONDS:
                        life["failures"] = 0  # (up long enough: it works, and its failures in a row end)
                    if kind == "bye":
                        self._bye.add(index)


def _figures(start: dict) -> tuple:
    """A start's (judged, failed, dropped, rejected, late, errors): rows written from its records, its own
    refusals and drops, records refused or not written here."""
    i, snd = start["intake"], start["sender"]
    rows = start["rows"]
    return (rows - start["failure_rows"], start["failure_rows"] + i.get("unrecorded", 0),
            i.get("dropped", 0) + snd.get("dropped", 0) + snd.get("rejected", 0),
            i.get("rejected", 0) + start["refused"], i.get("late", 0), start["errors"])


def _open(start: dict) -> int:
    """A start's copies not yet a row, a refusal or a drop."""
    judged, failed, dropped, rejected, _late, errors = _figures(start)
    return max(0, start["handed"] - judged - failed - dropped - rejected - errors)


__all__ = ["IntakePool", "intake_for", "partition_key", "workers_from"]
