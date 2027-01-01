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

A line with no request body (a gateway's usage or spend log: LiteLLM's StandardLoggingPayload is one) cannot be
replayed: nothing of its prompt is there to fingerprint. It is still a request with tokens, a cost and timings, so
it is recorded as a row that was not judged (usage_entry_of, record_usage_only): cause `unknown`, detail
`usage_only`, no avoidable tokens, and evidence that says no request body was logged. Such a line needs a start
time (the names above), a model and usage with prompt tokens:

  model          model
  usage          usage (an object), else the response's usage, else metadata.usage_object (LiteLLM), else the line's
                 own counts: prompt_tokens, completion_tokens, input_tokens, output_tokens, cached_tokens,
                 cache_read_input_tokens, cache_creation_input_tokens, prompt_tokens_details, input_tokens_details
  session        the logged X-Prefixwise-Session-Id header, else session_id   (the agent likewise: agent_id)
  request id     id, request_id   (with the start time and the usage, what tells a line logged twice)
  skipped        cache_hit true: answered from the gateway's own response cache, it reached no provider

and reads the end time, the status and the owner by the names above. Not read: the log's own cost (dollars are the
price table's, as for every row), a trace id (LiteLLM's is a new id for each call that names no session), and a
`messages` list (it is not the body that was sent).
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
# A line with no request body (usage_entry_of): its model, its usage object, or its own counts, and its id.
MODEL_KEYS = ("model",)
USAGE_KEYS = ("usage",)
COUNT_KEYS = ("prompt_tokens", "completion_tokens", "input_tokens", "output_tokens", "cached_tokens",
              "cache_read_input_tokens", "cache_creation_input_tokens", "prompt_tokens_details", "input_tokens_details")
ID_KEYS = ("id", "request_id")
LABEL_KEYS = {"session": ("x-prefixwise-session-id", "session_id"), "agent": ("x-prefixwise-agent-id", "agent_id")}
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
        no_duration = not _finite(ms) and not _finite(s)
    else:
        no_duration = False
    ttft = _get(raw, TTFT_MS_KEYS)
    first = parse_time(_get(raw, FIRST_BYTE_KEYS))
    ttft_from_log = first is None and _finite(ttft)
    if ttft_from_log:
        first = start + float(ttft) / 1000.0
    return {"start": start, "end": max(start, end), "body": body, "response": response,
            "provider": _provider(raw, body, response),
            "headers": owner_headers(raw),
            "status": status,
            # When the answer began: the cache entry existed from then on.
            "first": min(max(first, start), max(start, end)) if first is not None else max(start, end),
            # When the log says so, the time to the answer's first bytes (recorded for a streamed call only).
            "ttft_ms": float(ttft) if no_duration and ttft_from_log else
                       (min(max(first, start), max(start, end)) - start) * 1000 if first is not None else None,
            # A log without durations says nothing about overlap: its requests are
            # replayed one after another, never as in flight together.
            "timed": _get(raw, END_KEYS + LATENCY_MS_KEYS + LATENCY_S_KEYS) is not None,
            "line": where}


def _logged_usage(raw: dict, response) -> dict | None:
    """The usage of a line with no request body, as the pricing functions read a provider's: the first of the line's
    `usage` object, its response's, LiteLLM's metadata.usage_object, and the line's own counts (COUNT_KEYS). None
    when it has none, or one whose counts are not counts (pricing.usage_problem).

    A gateway's merged shape (OpenAI's prompt_tokens with Anthropic's cache_read_input_tokens and
    cache_creation_input_tokens beside it, as LiteLLM reports Claude's usage) is read as OpenAI's, whose
    prompt_tokens includes the cached tokens: where it has no prompt_tokens_details, those two are its cached and
    written tokens."""
    from .pricing import usage_problem
    metadata = _json(_get(raw, ("metadata",)))
    lowered = {str(k).lower(): v for k, v in raw.items()}
    for usage in (_json(_get(raw, USAGE_KEYS)), response.get("usage") if isinstance(response, dict) else None,
                  metadata.get("usage_object") if isinstance(metadata, dict) else None,
                  {k: lowered[k] for k in COUNT_KEYS if lowered.get(k) is not None}):
        if isinstance(usage, dict) and usage:
            break
    else:
        return None
    if usage_problem(usage):
        return None
    for counts in (usage, usage.get("prompt_tokens_details"), usage.get("input_tokens_details")):
        if counts is not None and not isinstance(counts, dict):
            return None
        for key, value in (counts or {}).items():
            if key.endswith("_tokens") and (isinstance(value, bool) or isinstance(value, float) and not value.is_integer()):
                return None  # int() would silently turn these into counts
    if "prompt_tokens" in usage and not isinstance(usage.get("prompt_tokens_details"), dict):
        beside = {name: usage[key] for name, key in (("cached_tokens", "cache_read_input_tokens"),
                                                     ("cache_write_tokens", "cache_creation_input_tokens"))
                  if usage.get(key) is not None}
        if beside:
            usage = dict(usage, prompt_tokens_details=beside)
    return usage


def usage_entry_of(raw, where: str = "") -> dict | None:
    """One logged line with no request body (a usage or spend log's: the field names in this module's docstring), as
    record_usage_only takes it: start, end, timed, model, provider, usage, session, agent, headers, status, id,
    repeats, line (`where`). None when the line has a request body (it is entry_of's to read, or to refuse), no
    start time or no model, was answered from the gateway's own response cache (it reached no provider), or
    carries no usage with prompt tokens (a line that says its call failed needs none: its row is a failure's)."""
    if not isinstance(raw, dict) or isinstance(_json(_get(raw, REQUEST_KEYS)), dict):
        return None
    start, model, logged = parse_time(_get(raw, START_KEYS)), _get(raw, MODEL_KEYS), _get(raw, STATUS_KEYS)
    try:
        status = _status(logged)
    except ValueError:  # (a number that is no status: refused)
        return None
    if start is None or not isinstance(model, str) or not model.strip() or _get(raw, ("cache_hit",)) is True:
        return None
    usage, provider = {}, "openai"
    if not _failed(logged, None):
        if status >= 400:  # a status in other words ("started", "pending"): not a call's end
            return None
        from .pricing import breakdown, completion_tokens_of, normalize_usage
        usage = _logged_usage(raw, _json(_get(raw, RESPONSE_KEYS)))
        provider = _provider({}, {}, {"usage": usage or {}})  # by the usage's shape: Anthropic's, else OpenAI's
        try:  # every count the row is made of (record_usage_only) is read here: one of the wrong type is no usage
            if usage is None or normalize_usage(provider, usage)[0] <= 0:
                return None
            breakdown(provider, usage), completion_tokens_of(provider, usage)
        except (AttributeError, OverflowError, TypeError, ValueError):
            return None
    logged_end = _get(raw, END_KEYS)
    end = parse_time(logged_end)
    if logged_end is not None and end is None:
        return None
    if end is None:
        ms, seconds = _get(raw, LATENCY_MS_KEYS), _get(raw, LATENCY_S_KEYS)
        duration = ms if ms is not None else seconds
        if duration is not None:
            if not _finite(duration):
                return None
            end = start + (duration / 1000.0 if ms is not None else duration)
    if end is not None and end < start:
        end = None  # clocks out of order: keep the usage without claiming a latency
    # A malformed time must not become a measured zero or break the report's date range.
    if not -62135596800 <= start <= (end if end is not None else start) < 253402300800:
        return None
    from .proxy import _CONTROL, _short_id
    if not _short_id(model) or _CONTROL.search(model):
        return None
    headers = owner_headers(raw)
    labels = {}
    for label, (header, field) in LABEL_KEYS.items():  # ids as the proxy takes them: a usable string, else none
        value = _short_id(headers.get(header) or _get(raw, (field,)))
        labels[label] = value if value and not _CONTROL.search(value) else None
    rid = _get(raw, ID_KEYS)
    return {"start": start, "end": start if end is None else end, "model": model.strip(), "provider": provider, "usage": usage,
            **labels, "headers": headers, "status": status, "id": rid if isinstance(rid, str) and rid else None,
            "repeats": 0,  # how many more lines logged this same request (read_log_counts)
            "timed": end is not None, "line": where}


def read_log(path: str | os.PathLike) -> tuple[list[dict], int]:
    """(entries, lines that could not be used). See read_log_counts."""
    entries, bad, _ = read_log_counts(path)
    return entries, bad


def read_log_counts(path: str | os.PathLike,
                    usage_only: list | None = None, *, trace: list | None = None) -> tuple[list[dict], int, list[int]]:
    """(entries, lines that could not be used, and for each line that repeats a request already read,
    the index in entries of the request it repeats). Each entry: start, end, provider, body, response, headers, status, line. A directory
    reads every *.jsonl / *.json file in it, in name order. A request logged twice (a shipper that
    retried, two files that overlap) is counted once. Two lines are the same request only when the
    response id, the start time and the request body are all equal: an id alone is not enough (a
    gateway's response cache answers later requests with the stored id, and some servers number their
    responses from zero each run). Of two such lines, the one whose response reports usage is kept.
    A response with no id cannot be told from another, so it is always kept.

    With `usage_only` (a list), a line that is no entry but a usage log's (usage_entry_of) is appended to it and
    not counted as unusable. One logged twice (the same id, start time and usage) is appended once, and counted
    on the first (`repeats`); without an id it is always kept.

    If given, `trace` collects block observations among rejected lines of a single file. They remain
    skipped for replay, even in a mixed file."""
    p = Path(path)
    files = sorted(f for f in p.iterdir() if f.suffix in (".jsonl", ".json")) if p.is_dir() else [p]
    entries, bad, repeated = [], 0, []
    seen: dict = {}  # (response id, start, hash of the body) -> index in entries
    seen_usage: dict = {}  # (id, start, the usage) -> the usage-only line first read with them
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except (ValueError, RecursionError):
                    bad += 1
                    continue
                try:
                    entry = entry_of(raw, f"{f.name}:{n}")
                except Exception:  # noqa: BLE001 - a line built to break the reader is a bad line, not a crash
                    entry = None
                if entry is None and usage_only is not None:
                    try:
                        line_usage = usage_entry_of(raw, f"{f.name}:{n}")
                    except Exception:  # noqa: BLE001 - as above
                        line_usage = None
                    if line_usage is not None:
                        same = (line_usage["id"], line_usage["start"],
                                json.dumps(line_usage["usage"], sort_keys=True, default=str))
                        if line_usage["id"] and same in seen_usage:
                            seen_usage[same]["repeats"] += 1
                            continue
                        seen_usage[same] = line_usage
                        usage_only.append(line_usage)
                        continue
                if entry is None:
                    if trace is not None and f == p:
                        from .block_trace import trace_entry
                        if observation := trace_entry(raw, n):
                            trace.append(observation)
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


def record_usage_only(entries: list[dict], ledger_path: str, *, prices: str | None = None) -> dict:
    """Write usage-only lines (usage_entry_of) to the ledger, each at its own time, as rows that were not judged.

    Such a line has what a turn an edge shed under load has (Collector.ingest_shed): its usage, timing and labels,
    and no fingerprints. It is recorded the same way: its tokens and cost, so spend and the share read from the
    cache stay whole, cause `unknown`, nothing avoidable, detail `usage_only`, and evidence that says no request
    body was logged and what the usage shows (classifier.NO_REQUEST_BODY: the report counts such rows apart and
    leaves them out of the misses of unknown cause). A line whose call failed is a failed request's row, as the
    proxy's. Returns counts: imported, failed, first and last (the earliest start and latest end recorded)."""
    import uuid

    from .classifier import NO_CACHED_COUNT, NO_REQUEST_BODY
    from .ledger import Ledger, LedgerEntry
    from .pricing import (PriceTable, breakdown, cache_reported, completion_tokens_of, normalize_usage,
                          write_12h_reported)
    from .proxy import labels_of
    stats = {"imported": 0, "failed": 0, "first": None, "last": None}
    if not entries:  # (a log of logged requests alone: the ledger is not opened again)
        return stats
    table = PriceTable.load(prices)
    ledger = Ledger(ledger_path, writer=True)
    try:
        for e in entries:
            provider, usage, model = e["provider"], e["usage"], e["model"]
            common = dict(session_id=e["session"] or "default", agent_id=e["agent"] or "proxy", provider=provider,
                          model=model, avoidable_tokens=0, avoidable_cost=None, request_id=str(uuid.uuid4()),
                          status=e["status"], latency_ms=(e["end"] - e["start"]) * 1000.0 if e["timed"] else None,
                          **labels_of(e["headers"]), edge=EDGE)
            if e["status"] >= 400:
                ledger.record(LedgerEntry(cause=None, prompt_tokens=0, cached_tokens=0, error=f"http_{e['status']}",
                                          **common), at=ended(e))
                stats["failed"] += 1
                continue
            prompt, cached = normalize_usage(provider, usage)
            parts = breakdown(provider, usage)
            shows = (f": {cached} of {prompt} prompt tokens were read from the cache"
                     if cache_reported(provider, usage, model) else f"; {NO_CACHED_COUNT}")
            entry = LedgerEntry(
                cause="unknown", legit=None, prompt_tokens=prompt, cached_tokens=cached,
                completion_tokens=completion_tokens_of(provider, usage), **table.cost_fields(model, provider, usage),
                uncached_tokens=parts.uncached_input, cache_write_tokens=parts.writes,
                cache_write_12h_tokens=write_12h_reported(provider, usage), detail="usage_only",
                evidence=NO_REQUEST_BODY + shows, **common)
            if entry.cost is not None:
                entry.price_as_of = table.as_of
            ledger.record(entry, at=ended(e))
            stats["imported"] += 1
            stats["first"] = e["start"] if stats["first"] is None else min(stats["first"], e["start"])
            stats["last"] = ended(e) if stats["last"] is None else max(stats["last"], ended(e))
        ledger.flush()  # imported means committed
    finally:
        ledger.close()
    return stats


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
