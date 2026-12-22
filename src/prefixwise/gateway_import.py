"""Import a gateway's request log: the same verdicts the live proxy would have given, from logs.

A gateway, an inference provider or a LiteLLM deployment usually logs each request with its body,
the response (with usage) and when it started and finished. Putting a proxy in production to try
Prefixwise is a change to make carefully; replaying a day of those logs is not. This replays every
logged request through the proxy's own pipeline (fingerprinting, conversation lanes, the
classifier, details, pricing), on the log's own clock, with no network:

- each entry becomes a start event (the request is prepared, as when it reached the proxy) and an
  end event (the logged response is recorded, as when it came back), processed in time order, so
  requests that overlapped in the log overlap in the replay and the in-flight checks (a request
  sent before the previous turn's response, a parallel request sent before the cache was written)
  see what they saw live;
- inside the replay the proxy's and the ledger's clock is the log's time, so gaps between turns,
  TTL checks and the ledger's timestamps are the logged ones.

The log is JSON Lines, one request per line. Field names are matched case-insensitively from the
lists below, so most gateway logs import as they are; nothing is required beyond a request body and
a response with usage.

  request body   request, request_body, body, req
  response       response, response_body, resp, output
  start time     start_time, startTime, started_at, timestamp, ts, created_at, time   (unix s/ms or ISO 8601)
  end time       end_time, endTime, completed_at, finished_at   (or start + latency_ms / duration_ms / duration)
  headers        request_headers, headers   (session ids: X-Prefixwise-Session-Id, x-session-id, ...; the owner:
                 X-Prefixwise-Team, X-Prefixwise-Org, X-Prefixwise-Project; the tag: X-Prefixwise-Tag)
  owner          team, org, project   (used where the logged headers name none; a log whose org or project field
                 means something else, a provider's organization or a cloud project, is read as the owner too)
  tag            tag   (a plain label, used where the logged headers name none)
  first byte     ttft_ms, time_to_first_token_ms, completion_start_time   (optional; otherwise the end; recorded as the
                 row's ttft_ms when the call was streamed)
  status         status, status_code   (a number; "success"/"ok" is 200, any other text a failure; default 200)
  provider       provider   (otherwise inferred: Anthropic's message shape, else OpenAI's)

Prompt text is read from the log to fingerprint it and is never stored: the ledger holds the same
hashes, counts and verdicts as the proxy's.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import heapq
import json
import math
import os
import time as _time
from pathlib import Path

REQUEST_KEYS = ("request", "request_body", "body", "req")
RESPONSE_KEYS = ("response", "response_body", "resp", "output")
START_KEYS = ("start_time", "starttime", "started_at", "timestamp", "ts", "created_at", "time")
END_KEYS = ("end_time", "endtime", "completed_at", "finished_at")
LATENCY_MS_KEYS = ("latency_ms", "duration_ms")
LATENCY_S_KEYS = ("duration", "latency")
HEADER_KEYS = ("request_headers", "headers")
TTFT_MS_KEYS = ("ttft_ms", "time_to_first_token_ms")
FIRST_BYTE_KEYS = ("completion_start_time", "completionstarttime", "first_token_time")
STATUS_KEYS = ("status", "status_code")
EDGE = "import-gateway"  # the edge an imported row is recorded as (GLOSSARY.md: Edge)


def headers_key(raw: dict):
    """The key of `raw` its logged headers are read from: the first of HEADER_KEYS it has with a value (in any letter
    case; of several spellings of one name, the last), or None."""
    for name in HEADER_KEYS:
        spelled = [k for k in raw if str(k).lower() == name]
        if spelled and raw[spelled[-1]] is not None:
            return spelled[-1]
    return None


def owner_headers(raw: dict) -> dict:
    """The logged request headers, lower-cased (a header logged as null is no header), with the owner (team, org,
    project) and the tag taken from the entry's own fields where the headers name none: replayed through
    the proxy, which reads and checks them (proxy.labels_of). Never the server's own carrier of an org binding (proxy.ORG_BOUND_KEY)."""
    from .proxy import LABEL_HEADERS, ORG_BOUND_KEY
    key = headers_key(raw)
    logged = raw[key] if key is not None else None
    headers = ({str(k).lower(): str(v) for k, v in logged.items() if v is not None and str(k).lower() != ORG_BOUND_KEY}
               if isinstance(logged, dict) else {})
    for name, header in LABEL_HEADERS.items():
        value = _get(raw, (name,))
        if header not in headers and isinstance(value, str):
            headers[header] = value
    return headers


class _Clock:
    """A replay's clock (PrefixwiseProxy.clock): time() is the replayed call's time; everything else
    (perf_counter, sleep, strftime) is the real `time` module's."""

    def __init__(self) -> None:
        self.now = 0.0

    def time(self) -> float:
        return self.now

    def __getattr__(self, name):
        return getattr(_time, name)


def _get(entry: dict, keys: tuple):
    lowered = {str(k).lower(): v for k, v in entry.items()}
    for k in keys:
        if k in lowered and lowered[k] is not None:
            return lowered[k]
    return None


def _json(value):
    """A body may be logged as an object or as a JSON string."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return None
    return value


def parse_time(value) -> float | None:
    """Unix seconds, unix milliseconds, or ISO 8601 (a trailing Z, or no zone, is UTC)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            v = float(value)
        except OverflowError:  # (an integer too large for a float: no time)
            return None
        if not math.isfinite(v):  # (NaN and Infinity, which Python's json reads)
            return None
        return v / 1e9 if v > 1e17 else v / 1e6 if v > 1e14 else v / 1e3 if v > 1e11 else v  # ns, us, ms, s
    if isinstance(value, str):
        text = value.strip()
        try:
            return parse_time(float(text))
        except ValueError:
            pass
        try:
            when = _dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=_dt.timezone.utc)
        return when.timestamp()
    return None


def _finite(value) -> bool:
    """A number that is one: not a bool, finite, small enough for a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _status(value) -> int:
    """A logged status: a number (or numeric text) as is; "success"/"ok" is 200; other text
    ("failure", "error") is a failure; absent is 200. Raises ValueError for a number that is no status (NaN,
    Infinity, outside 0 to 999): the line or copy is refused."""
    if value is None:
        return 200
    if isinstance(value, bool):
        return 200 if value else 500
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value) or not 0 <= value < 1000:
            raise ValueError(f"not a status: {value!r}"[:80])
        return int(value)
    text = str(value).strip().lower()
    if text.isdigit():
        if len(text) > 3:
            raise ValueError(f"not a status: {text[:20]!r}")
        return int(text)
    return 200 if text in ("success", "succeeded", "ok", "completed") else 500


ERROR_WORDS = ("error", "failure", "failed", "fail")


def _failed(logged_status, response) -> bool:
    """A line that says its call failed, so it is a failed request's row even with no response object (its error
    body text, or none): a status of 400 or more (a number, or numeric text), or an error word ("error",
    "failure", "failed"). Not a status in other words ("started", "pending"): such a line is not a call's end, and
    without a response object it is skipped, as before."""
    if isinstance(logged_status, bool):
        return logged_status is False
    if isinstance(logged_status, (int, float)) or str(logged_status or "").strip().isdigit():
        return _status(logged_status) >= 400
    return str(logged_status or "").strip().lower() in ERROR_WORDS


def _provider(entry: dict, body: dict, response: dict) -> str:
    named = str(_get(entry, ("provider",)) or "").lower()
    if named in ("anthropic", "openai"):
        return named
    usage = response.get("usage") or {}
    if response.get("type") == "message" or "input_tokens" in usage and "cache_read_input_tokens" in usage \
            or ("system" in body and "max_tokens" in body and "messages" in body and "input" not in body):
        return "anthropic"
    return "openai"


def entry_of(raw, where: str = "") -> dict | None:
    """One logged request, or one copy a gateway sent (the field names in this module's docstring), as the replay
    takes it: start, end, first (when the answer began), provider, body, response, headers, status, timed, line
    (`where`). None when it has no request body, no start time, or no response object (a failed call needs none,
    see _failed: its row is a failure's)."""
    if not isinstance(raw, dict):
        return None
    body, response = _json(_get(raw, REQUEST_KEYS)), _json(_get(raw, RESPONSE_KEYS))
    start = parse_time(_get(raw, START_KEYS))
    logged = _get(raw, STATUS_KEYS)
    try:
        status = _status(logged)
    except ValueError:  # (a number that is no status: refused)
        return None
    if not isinstance(response, dict) and _failed(logged, response):
        response = {}  # a failed call's error body may be text, or absent: it is still a failed request's row
    if not isinstance(body, dict) or not isinstance(response, dict) or start is None:
        return None
    if "usage" not in response and ("completion_tokens" in response or "output_tokens" in response):
        # A stream's final usage object, logged on its own (#166). Only one with output tokens: Anthropic's
        # count_tokens reply, {"input_tokens": N}, is no call's usage and stays a response without one.
        response = {"usage": response}
    from .pricing import usage_problem
    if usage_problem(response.get("usage")):  # (a count that is not one would forge the row's tokens and cost)
        return None
    logged_end = _get(raw, END_KEYS)
    end = parse_time(logged_end)
    if end is None and logged_end is not None and not isinstance(logged_end, str):
        return None  # (an end time that is a number and no time: NaN, Infinity, too large)
    if end is None:
        ms = _get(raw, LATENCY_MS_KEYS)
        s = _get(raw, LATENCY_S_KEYS)
        end = start + (float(ms) / 1000.0 if _finite(ms) else float(s) if _finite(s) else 0.0)
    ttft = _get(raw, TTFT_MS_KEYS)
    first = parse_time(_get(raw, FIRST_BYTE_KEYS))
    if first is None and _finite(ttft):
        first = start + float(ttft) / 1000.0
    return {"start": start, "end": max(start, end), "body": body, "response": response,
            "provider": _provider(raw, body, response),
            "headers": owner_headers(raw),
            "status": status,
            # When the answer began: the cache entry existed from then on.
            "first": min(max(first, start), max(start, end)) if first is not None else max(start, end),
            # When the log says so, the time to the answer's first bytes (recorded for a streamed call only).
            "ttft_ms": (min(max(first, start), max(start, end)) - start) * 1000 if first is not None else None,
            # A log without durations says nothing about overlap: its requests are
            # replayed one after another, never as in flight together.
            "timed": _get(raw, END_KEYS + LATENCY_MS_KEYS + LATENCY_S_KEYS) is not None,
            "line": where}


def read_log(path: str | os.PathLike) -> tuple[list[dict], int]:
    """(entries, lines that could not be used). See read_log_counts."""
    entries, bad, _ = read_log_counts(path)
    return entries, bad


def read_log_counts(path: str | os.PathLike) -> tuple[list[dict], int, list[int]]:
    """(entries, lines that could not be used, and for each line that repeats a request already read,
    the index in entries of the request it repeats). Each entry: start, end, provider, body, response, headers, status, line. A directory
    reads every *.jsonl / *.json file in it, in name order. A request logged twice (a shipper that
    retried, two files that overlap) is counted once. Two lines are the same request only when the
    response id, the start time and the request body are all equal: an id alone is not enough (a
    gateway's response cache answers later requests with the stored id, and some servers number their
    responses from zero each run). Of two such lines, the one whose response reports usage is kept.
    A response with no id cannot be told from another, so it is always kept."""
    p = Path(path)
    files = sorted(f for f in p.iterdir() if f.suffix in (".jsonl", ".json")) if p.is_dir() else [p]
    entries, bad, repeated = [], 0, []
    seen: dict = {}  # (response id, start, hash of the body) -> index in entries
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                try:
                    entry = entry_of(raw, f"{f.name}:{n}")
                except Exception:  # noqa: BLE001 - a line built to break the reader is a bad line, not a crash
                    entry = None
                if entry is None:
                    bad += 1
                    continue
                rid = entry["response"].get("id")
                again = None
                if isinstance(rid, str) and rid:
                    same = (rid, entry["start"], hashlib.sha256(
                        json.dumps(entry["body"], sort_keys=True, default=str).encode("utf-8", "surrogatepass")).digest())
                    again = seen.get(same)
                    if again is not None:
                        repeated.append(again)
                        if entries[again]["response"].get("usage") or not entry["response"].get("usage"):
                            continue  # the line already kept says as much or more
                    else:
                        seen[same] = len(entries)
                if again is not None:
                    entries[again] = entry  # the same request, this time with its usage
                else:
                    entries.append(entry)
    return entries, bad, repeated


def ended(e: dict) -> float:
    """When the entry's request is recorded: its end, or its start when the log gave no duration
    (such requests are replayed start to end at once)."""
    return e["end"] if e.get("timed", True) else e["start"]


def pipeline(ledger_path: str | None = None, *, collector=None, engine: str | None = None,
             hmac_key: bytes | None = None, prices: str | None = None, otel: str = ""):
    """The proxy a replay runs calls through: its prepare / finalize with no network. No PREFIXWISE_* variable of
    a live deployment (a remote collector, an engine, KV events, fixes, Azure deployments) leaks in: those are
    set empty. hmac_key None reads PREFIXWISE_HMAC_KEY, as every edge does (b"": no key); prices None, the
    built-in table and PREFIXWISE_PRICES. With `collector`, rows go to that collector's ledger (the copy intake,
    on collect's) and ledger_path is not used. otel: a span per call (prefixwise.otel; "" off)."""
    from .proxy import PrefixwiseProxy
    proxy = PrefixwiseProxy(ledger_path=ledger_path or ":memory:", mock=False, upstream_url="http://gateway-log.invalid",
                            hmac_key=hmac_key, engine=engine or "", kv_events="", fixes=(), otel=otel,
                            collector_url="", prices=prices, azure_deployments="", collector=collector)
    proxy.edge = EDGE
    return proxy


class Replay:
    """Logged or copied calls through the proxy's pipeline, in the order of their own times, on their own clock.

    The one path `import gateway` and the copy intake share. Each entry (entry_of) is three events: its request
    reaches the proxy (prepare), its answer begins (the cache entry exists), its response is recorded
    (finalize), at its own start, first-byte and end times. Events are taken in time order, so calls that
    overlapped overlap here and the in-flight checks see what they saw live; the proxy's clock is the event's
    time, so gaps, TTLs and the rows' times are the calls' own.

        r = Replay(pipeline(path)); r.add(entry); r.run(); r.close()     # import gateway: all, then run
        r.add(entry, hold_until=now + window); r.run(until=now)          # the intake: each held a while first

    `add(entry, hold_until)`: an entry's events wait until `run(until)` is called with until >= hold_until
    (none: they are ready at once). `run` takes events in time order while the earliest is ready, so an entry
    still held holds back every later event: entries added within each other's hold are taken in the order of
    their own times, whatever order they were added in. An event earlier than one already taken (its entry came
    after its hold could cover) is still taken, at its own time, and its entry counted `late`.

    `stats`: imported, failed (a malformed body, an error status, a row not written), late, held (entries
    added, not yet recorded), first and last (the earliest start and latest end imported). Not thread-safe:
    one thread adds and runs. The entries' bodies are let go once their response is recorded."""

    def __init__(self, proxy, *, count_since: float | None = None, shared: bool = False, on_done=None):
        """proxy: pipeline(). count_since: count only the entries that ended at or after it (all are run).
        shared: the proxy writes to a collector it does not own (close() leaves that collector's ledger open).
        on_done: called with each entry once it is let go (recorded, or not preparable), on the running thread."""
        from .proxy import is_responses_body
        self.proxy, self.count_since, self.shared, self.on_done = proxy, count_since, shared, on_done
        self._responses = is_responses_body
        self.clock = _Clock()
        proxy.clock = self.clock
        # (unrecorded: of the failed, those that left no row at all: a request that could not be prepared)
        self.stats = {"imported": 0, "failed": 0, "late": 0, "held": 0, "unrecorded": 0, "first": None, "last": None}
        self._events: list = []  # heap of (time, order, n, step)
        self._entries: dict[int, dict] = {}  # n -> entry, until its response is recorded
        self._hold: dict[int, float] = {}  # n -> hold_until
        self._ctxs: dict[int, dict] = {}  # n -> the request's context, between prepare and finalize
        self._late: set[int] = set()
        self._n = 0
        self._taken = None  # the time of the latest event taken

    def add(self, entry: dict, hold_until: float | None = None) -> None:
        n, self._n = self._n, self._n + 1
        self._entries[n] = entry
        self.stats["held"] += 1
        if hold_until is not None:
            self._hold[n] = hold_until
        start = entry["start"]
        if not entry.get("timed", True):  # no durations: start, first byte, end at once, one after another
            for step in (0, 1, 2):
                heapq.heappush(self._events, (start, 1, n, step))
            return
        # At equal times a response lands before the next request starts, except a request's own,
        # which comes after its start.
        first, end = entry.get("first", entry["end"]), entry["end"]
        heapq.heappush(self._events, (start, 1, n, 0))
        heapq.heappush(self._events, (first, 0 if first > start else 1, n, 1))
        heapq.heappush(self._events, (end, 0 if end > start else 1, n, 2))

    def run(self, until: float | None = None, stop=None) -> None:
        """Take the ready events in time order: all of them when until is None. `stop`: asked before each event;
        True ends the run there."""
        while self._events and not (stop is not None and stop()):
            t, _order, n, step = self._events[0]
            if until is not None and self._hold.get(n, until) > until:
                return
            heapq.heappop(self._events)
            if self._taken is not None and t < self._taken and n not in self._late:
                self._late.add(n)
                self.stats["late"] += 1
            self._taken = t if self._taken is None else max(self._taken, t)
            self.clock.now = t
            self._step(n, step, t)

    def _counted(self, e: dict) -> int:
        return int(self.count_since is None or ended(e) >= self.count_since)

    def _done(self, n: int) -> dict:
        self._hold.pop(n, None)
        self._late.discard(n)
        e = self._entries.pop(n)
        self.stats["held"] -= 1
        if self.on_done is not None:
            self.on_done(e)
        return e

    def _step(self, n: int, step: int, t: float) -> None:
        proxy, e, stats = self.proxy, self._entries[n], self.stats
        if step == 1:  # the answer began: the request's cache entry exists
            if n in self._ctxs:
                proxy.response_started(self._ctxs[n])
            return
        if step == 0:  # the request reaches the proxy
            body = {k: v for k, v in e["body"].items() if k not in ("stream", "stream_options")}
            api = "responses" if e["provider"] == "openai" and self._responses(body) else "chat"
            try:
                ctx = proxy.prepare(e["provider"], body, e["headers"], api=api)
            except Exception:  # noqa: BLE001 - a malformed body: skip it, like the proxy's 400
                stats["failed"] += self._counted(e)
                self._failed_at_start(n)
                return
            # The stream fields are left out of what is prepared (a replay never streams), but the row
            # still says whether the logged call was streamed, as the proxy's does (#275).
            ctx["stream"] = bool(e["body"].get("stream"))
            if e.get("ttft_ms") is not None:
                ctx["ttft_ms"] = e["ttft_ms"]
            ctx["span_start"] = t
            if e.get("edge"):  # the sender named itself (the copy intake): its rows are its own
                ctx["edge"] = e["edge"]
            self._ctxs[n] = ctx
            return
        e = self._done(n)
        ctx = self._ctxs.pop(n, None)
        if ctx is None:
            return
        ctx["span_end"] = t
        if e["status"] >= 400:
            proxy.record_failure(ctx, e["status"], e["response"])
            stats["failed"] += self._counted(e)
            return
        _, entry = proxy.finalize_safely(ctx, e["status"], e["response"])
        if entry is None:
            stats["failed"] += self._counted(e)
            return
        if not self._counted(e):
            return
        stats["imported"] += 1
        stats["first"] = e["start"] if stats["first"] is None else min(stats["first"], e["start"])
        stats["last"] = t if stats["last"] is None else max(stats["last"], t)

    def _failed_at_start(self, n: int) -> None:
        """A request that could not be prepared has nothing to record: its later events are dropped with it."""
        self.stats["unrecorded"] += 1
        self._events = [ev for ev in self._events if ev[2] != n]
        heapq.heapify(self._events)
        self._done(n)

    def close(self) -> None:
        """Stop the pipeline. Its own ledger is closed (its writer's lock goes now, not when it is freed); a
        shared collector's is left to its owner."""
        if self.shared:
            self.proxy.threads.close()
            return
        self.proxy.close()
        self.proxy.ledger.close()


def replay(entries: list[dict], ledger_path: str, *, engine: str | None = None, hmac_key: bytes | None = None,
           prices: str | None = None, count_since: float | None = None) -> dict:
    """Run the entries through the proxy pipeline on the log's clock. Returns import counts, of the
    requests that ended at or after count_since when it is given (all are replayed either way)."""
    r = Replay(pipeline(ledger_path, engine=engine, hmac_key=hmac_key or b"", prices=prices), count_since=count_since)
    try:
        for e in entries:
            r.add(e)
        r.run()
    finally:
        r.close()
    return {k: r.stats[k] for k in ("imported", "failed", "first", "last")}
