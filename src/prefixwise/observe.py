"""Live gateway events: what POST /api/v1/observe hands to the pipeline.

A gateway plugin posts each request after it finished: the body it sent the provider, the response
(or a stream's final usage), when it started and ended, the headers. That is a line of a gateway
log (prefixwise.gateway_import), so it is parsed the same way and run through the same steps the
import replays: the request is sent, the answer began, the response is recorded. The difference is
that the events arrive live, from many threads, and not quite in order:

- every step of every event waits in one heap, ordered by the event's own time, as the import
  sorts a log. A step runs only once its event has been here HOLD seconds, so an event posted a
  little after one that came earlier in the log (the plugin's threads raced, a retry) is still
  ahead of it when they run. Turns of one conversation are therefore recorded in turn order, and
  requests that overlapped overlap, as in the import;
- what the hold cannot cover is a request that runs longer than HOLD: it is posted when it ends,
  so a long request is recorded after a shorter one that started later and ended first. Turns sent
  one after another are never affected (a turn starts after the previous one ended). Requests that
  overlapped can be, and then a verdict can differ from the import's, which sees the whole log: the
  import says `sent_before_cache_written` where the observer cannot.
  An event later than the hold is still recorded, in the order it arrived, and counted as `late`;
- one worker thread runs the steps, so the pipeline sees one event at a time, off the request
  thread. It runs in observed mode (prepare(observed=True)): nothing is added to the request, no
  fix applies, no engine token is taken, no live stream is waited for, as the import replays a log. It runs on the events'
  own clock (prepare(at=), span_end), as the import does, never the wall clock or a swapped module
  clock, so live traffic through the same proxy is unaffected.

A 202 means queued, not recorded: the queue is in memory, so an event still waiting when the
process stops is lost, and close() reports how many. A repeat (the same response id, start time
and body as an event already queued or recently recorded: a plugin that retried a post whose 202
it missed) is counted and not queued again. If only the later copy reports usage, it replaces the
earlier one while that one still waits, as in the import; once recorded, a row is not changed. A
response with no id (a usage object alone) cannot be told from another, so it is never a repeat.

Prompt text is read to fingerprint it and is never stored. Standard library only.
"""

from __future__ import annotations

import collections
import heapq
import itertools
import json
import math
import os
import sys
import threading
import time

from .gateway_import import EntryError, apply_step, parse_entry, request_key, steps

# How long an event waits for an earlier turn of its conversation (the LiteLLM callback's wait).
HOLD_SECONDS = float(os.environ.get("PREFIXWISE_OBSERVE_HOLD_SECONDS", "2.0"))
# Events accepted but not yet recorded; beyond this a post is refused (503), never blocking.
MAX_PENDING = int(os.environ.get("PREFIXWISE_OBSERVE_MAX_PENDING", "10000"))
# The same bound in bytes of posted JSON: the queue holds the request bodies.
MAX_PENDING_BYTES = int(os.environ.get("PREFIXWISE_OBSERVE_MAX_PENDING_BYTES", str(256 * 1024 * 1024)))
# Events in one post.
MAX_BATCH = 1000
# An event dated further ahead of this clock than this is refused: one wrong clock would otherwise
# make every later event look late.
MAX_FUTURE_SECONDS = 300.0
# Keys of recently seen requests, for repeats (oldest forgotten first).
RECENT_KEYS = 10000


class Observer:
    """Takes parsed gateway events from any thread and records them through `proxy` in time order,
    on one worker thread (started on the first event)."""

    def __init__(self, proxy, hold: float | None = None, max_pending: int | None = None,
                 max_pending_bytes: int | None = None):
        from .proxy import is_responses_body

        self.proxy = proxy
        self.hold = HOLD_SECONDS if hold is None else float(hold)
        self.max_pending = MAX_PENDING if max_pending is None else int(max_pending)
        self.max_pending_bytes = MAX_PENDING_BYTES if max_pending_bytes is None else int(max_pending_bytes)
        self._is_responses_body = is_responses_body
        self._cond = threading.Condition()
        self._heap: list[tuple] = []  # (time, order, seq, step): steps() of every pending event
        self._events: dict[int, tuple[dict, float, int]] = {}  # seq -> (entry, arrived, bytes)
        self._bytes = 0  # the bytes of the events in _events
        self._recent: collections.OrderedDict = collections.OrderedDict()  # request_key -> seq
        self._started: set[int] = set()  # pending events whose first step has run (or is running)
        self._ctxs: dict[int, dict] = {}  # seq -> the request in flight between steps (worker only)
        self._seq = itertools.count()
        self._last = None  # the time of the last step run: an event earlier than it is late
        self._busy = False  # the worker is running a step (outside the lock)
        self._worker: threading.Thread | None = None
        self._closing = False
        self.stats = {"accepted": 0, "repeated": 0, "recorded": 0, "failed": 0, "rejected": 0,
                      "late": 0, "refused": 0}

    # -- the request thread ----------------------------------------------------------------

    def post(self, payload) -> tuple[int, dict]:
        """One event, or {"events": [...]}. Returns (status, reply). 202 when at least one event
        was queued or was a repeat; `rejected` lists each bad event by index and reason, and the
        good ones are still queued. 400 when no event could be used. 503 when the queue is full
        (nothing queued)."""
        if isinstance(payload, dict) and "events" in payload:
            raw = payload["events"]
            if not isinstance(raw, list):
                return 400, _err('"events" must be a list of events')
        else:
            raw = [payload]
        if not raw:
            return 400, _err('"events" is empty')
        if len(raw) > MAX_BATCH:
            return 400, _err(f"at most {MAX_BATCH} events per post, not {len(raw)}")
        now = time.time()
        entries, rejected, sizes = [], [], []
        for i, item in enumerate(raw):
            try:
                entry = parse_entry(item, f"event {i}")
                if not (math.isfinite(entry["start"]) and math.isfinite(entry["end"])):
                    raise EntryError("the event's times are not finite numbers")
                if entry["end"] > now + MAX_FUTURE_SECONDS:
                    raise EntryError(f"the event ends {entry['end'] - now:.0f} s after this server's clock "
                                     f"(more than {MAX_FUTURE_SECONDS:.0f} s ahead: check the plugin's clock)")
            except EntryError as exc:
                rejected.append({"index": i, "reason": str(exc)})
                continue
            entries.append(entry)
            sizes.append(len(json.dumps(item, default=str)))
        queued, repeated = self.submit(entries, sizes)
        if queued is None:
            return 503, _err(f"too many events waiting to be recorded ({self.max_pending} events, "
                             f"{self.max_pending_bytes} bytes); retry shortly")
        with self._cond:
            self.stats["rejected"] += len(rejected)
        reply: dict = {"accepted": queued}
        if repeated:
            reply["repeated"] = repeated
        if rejected:
            reply["rejected"] = rejected
            reply["error"] = {"message": f"{len(rejected)} of {len(raw)} events could not be used: "
                                         + rejected[0]["reason"] + (" (and others)" if len(rejected) > 1 else "")}
        if rejected and not queued and not repeated:
            return 400, reply
        return 202, reply

    def submit(self, entries: list[dict], sizes: list[int] | None = None) -> tuple[int | None, int]:
        """Queue parsed entries (gateway_import.parse_entry), skipping repeats. Returns (queued,
        repeated), or (None, 0) with nothing queued when they would take the queue past its
        event or byte bound, or the observer is closing."""
        sizes = sizes or [0] * len(entries)
        keys = [request_key(e) for e in entries]  # hashes the bodies: before the lock
        now = time.monotonic()
        with self._cond:
            fresh: list[tuple] = []
            here: dict = {}  # key -> its index in fresh: a repeat inside this post
            better: list[tuple] = []  # (seq, entry, size): replaces a waiting copy without usage
            repeated = 0
            for e, size, key in zip(entries, sizes, keys):
                if key is not None and key in here:
                    repeated += 1
                    if _adds_usage(e, fresh[here[key]][0]):
                        fresh[here[key]] = (e, size, key)
                elif key is not None and key in self._recent:
                    repeated += 1
                    seq = self._recent[key]
                    if seq in self._events and seq not in self._started and _adds_usage(e, self._events[seq][0]):
                        better.append((seq, e, size))
                else:
                    if key is not None:
                        here[key] = len(fresh)
                    fresh.append((e, size, key))
            total = sum(size for _, size, _ in fresh) + sum(
                size - self._events[seq][2] for seq, _, size in better)
            if (self._closing or len(self._events) + len(fresh) > self.max_pending
                    or self._bytes + total > self.max_pending_bytes):
                self.stats["refused"] += len(entries)
                return None, 0
            for seq, e, size in better:
                _, arrived, old = self._events[seq]
                self._events[seq] = (e, arrived, size)
                self._bytes += size - old
                self._heap = [s for s in self._heap if s[2] != seq] + steps(e, seq)
            heapq.heapify(self._heap)
            for e, size, key in fresh:
                seq = next(self._seq)
                self._events[seq] = (e, now, size)
                self._bytes += size
                if key is not None:
                    self._recent[key] = seq
                    while len(self._recent) > RECENT_KEYS:
                        self._recent.popitem(last=False)
                if self._last is not None and e["start"] < self._last:
                    self.stats["late"] += 1
                for step in steps(e, seq):
                    heapq.heappush(self._heap, step)
            self.stats["accepted"] += len(fresh)
            self.stats["repeated"] += repeated
            if self._worker is None and fresh:
                self._worker = threading.Thread(target=self._loop, name="prefixwise-observe", daemon=True)
                self._worker.start()
            self._cond.notify_all()
        return len(fresh), repeated

    def pending(self) -> int:
        with self._cond:
            return len(self._events)

    def snapshot(self) -> dict:
        with self._cond:
            return {**self.stats, "pending": len(self._events), "pending_bytes": self._bytes}

    # -- the worker ------------------------------------------------------------------------

    def _next(self):
        """The next step to run, waiting until its event has been here `hold` seconds (at once
        when closing). None when closing and nothing is left. Caller holds _cond."""
        while True:
            if not self._heap:
                if self._closing:
                    return None
                self._cond.wait()
                continue
            t, _order, seq, step = self._heap[0]
            wait = self._events[seq][1] + self.hold - time.monotonic()
            if wait > 0 and not self._closing:
                self._cond.wait(wait)  # an earlier event may arrive meanwhile and take the head
                continue
            heapq.heappop(self._heap)
            return t, seq, step

    def _loop(self) -> None:
        while True:
            with self._cond:
                nxt = self._next()
                if nxt is None:
                    return
                t, seq, step = nxt
                entry = self._events[seq][0]
                self._last = t if self._last is None else max(self._last, t)
                self._busy = True
                self._started.add(seq)
            crashed = False
            try:
                outcome = apply_step(self.proxy, entry, seq, step, t, self._ctxs, self._is_responses_body)
            except Exception:  # noqa: BLE001 - the pipeline fails open; never let the worker die
                outcome, crashed = "failed", True
                self._ctxs.pop(seq, None)
            with self._cond:
                self._busy = False
                if outcome is not None:
                    self.stats[outcome] += 1
                # Done with this event: recorded, refused at prepare, or broken mid-way. Its other
                # steps, if any are left, have nothing to do.
                if step == 2 or crashed or (step == 0 and outcome == "failed"):
                    self._drop(seq)
                    if step != 2:
                        self._heap = [s for s in self._heap if s[2] != seq]
                        heapq.heapify(self._heap)
                self._cond.notify_all()

    def _drop(self, seq: int) -> None:  # caller holds _cond
        _, _, size = self._events.pop(seq)
        self._bytes -= size
        self._started.discard(seq)

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait until everything queued so far is recorded (holds still apply). True if it was."""
        end = time.monotonic() + timeout
        with self._cond:
            while self._events or self._busy:
                left = end - time.monotonic()
                if left <= 0:
                    return False
                self._cond.wait(left)
        return True

    def close(self, timeout: float = 5.0) -> int:
        """Record what is still waiting at once (no more holds), then stop. Later posts are refused.
        Returns how many events were not recorded within `timeout`; the count is printed on stderr."""
        with self._cond:
            self._closing = True
            self._cond.notify_all()
            worker = self._worker
        if worker is not None:
            worker.join(timeout)
        left = self.pending()
        if left:
            print(f"prefixwise: {left} observed event(s) were not recorded before shutdown "
                  f"(the queue is in memory: a 202 is queued, not durable)", file=sys.stderr, flush=True)
        return left


def _adds_usage(new: dict, old: dict) -> bool:
    return bool(new["response"].get("usage")) and not old["response"].get("usage")


def _err(message: str) -> dict:
    return {"error": {"message": message}}
