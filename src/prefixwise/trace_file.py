"""Offline reading of one trace file: `prefixwise inspect PATH`.

For someone who has traces before they have traffic through Prefixwise. Two kinds of file:

- a Prefixwise ledger as JSON Lines: `prefixwise export`, or the file a `--sink file://` writes
  (prefixwise.sinks.JSONLSink). One row per model call, with Prefixwise's verdict on it.
- OpenTelemetry traces as OTLP JSON: one `{"resourceSpans": [...]}` object, or one per line. The spans
  Prefixwise exports (prefixwise.otel) carry its verdict; another instrumentation's GenAI spans carry
  token counts at most.

The answer has two parts. The graph: the calls in the file, grouped by layer and operation, and how
they connect by direct parent links (a span's trace id and span id: never a time, a name, a model or a
session). The review, one of three: `review` when verdicts in the file mark tokens avoidable, listed by
those tokens; `observe` when the file shows token counts without a verdict, or verdicts with nothing
avoidable; `abstain` when it supports neither, with the reason. No cause is named that a verdict in the
file did not name, and nothing here is a saving.

By default only counts, durations, flags and words from fixed lists are returned: never an id, a timestamp, a name,
a model or free text from the file. Explicit show_tool_names also permits short identifier labels.
The file is read once and nothing is written.
"""

from __future__ import annotations

import json
import math
import os
import re
import stat
import sys
from collections import Counter

from . import generation, metrics, repeated
from .classifier import CACHE_NOT_REPORTED, NO_CACHED_COUNT, SHED_UNDER_LOAD, MissCause
from .findings import CAUSE_PLAIN, ranked
from .ledger import SCHEMA_VERSION, TASK_SOURCES
from .next_step import FIX_PLAIN, SCOPE_TEXT, _count
from .records import valid_edge

# The most `inspect` reads by default: a file is parsed whole, in memory.
MAX_BYTES = 8 * 1024 * 1024
MAX_RECORDS = 20_000

LAYERS = ("app", "sdk", "gateway", "provider", "engine", "retrieval")
REVIEW, OBSERVE, ABSTAIN = "review", "observe", "abstain"

# gen_ai.operation.name values read here, with the layer each stands for (OpenTelemetry's GenAI attribute
# registry, read 2026-12-29). A span with any other value, or none, is counted with operation "unknown".
_MODEL_CALLS = ("chat", "generate_content", "text_completion")
_OPERATIONS = {**dict.fromkeys(_MODEL_CALLS + ("embeddings",), "provider"),
               "invoke_agent": "app", "execute_tool": "app", "retrieval": "retrieval"}
# A ledger row's edge (GLOSSARY.md: Edge), by its name without the version: the layer it recorded the call at and
# what it is. LiteLLM runs as an SDK or as a gateway, and an ASGI app can be any server, so neither names a layer.
_EDGES = {"prefixwise-wrap": ("sdk", "sdk"), "prefixwise-proxy": ("gateway", "proxy"),
          "import-gateway": ("gateway", "import"), "litellm": ("unknown", "callback"),
          "prefixwise-asgi": ("unknown", "asgi")}
# A ledger row's `api`, as the GenAI operation it is.
_APIS = {"chat": "chat", "messages": "chat", "responses": "chat", "generate_content": "generate_content"}
_CAUSES = {c.value for c in MissCause}
# Attributes that name the organization a span belongs to. None is standard: these are the names in common use.
_ORG_KEYS = ("org", "prefixwise.org", "tenant.id", "org.id", "organization.id")
_ROW_KEYS = {"cause", "prompt_tokens", "cached_tokens", "avoidable_tokens"}  # on every ledger row since schema 1
_UNREAD = object()  # an attribute that is there with a value this module does not read (an array, a double, bytes)

# What the file cannot show about its calls and how they connect. Printed as "<what>: N".
GAP_PLAIN = {
    "flat_ledger": "ledger rows, which have no parent link (the file shows calls, not how they connect)",
    "missing_parent": "spans whose parent is not in this file",
    "duplicate_id": "records with an id an earlier record already had",
    "cycle": "loops in the parent links",
    "several_roots": "spans without a parent in a trace that already had one",
    "missing_identity": "missing or invalid request, trace or span ids",
    "dropped_attributes": "spans whose exporter dropped attributes",
    "unknown_operation": "records with nothing read here that says what kind of call they are",
}
_UNJOINED = ("missing_identity", "duplicate_id", "cycle", "several_roots")
_LINK_GAPS = (*_UNJOINED, "missing_parent")

RANKED_TEXT = ("Listed by the tokens the verdicts in this file mark avoidable. The order says what to test first, "
               "not what a fix would save.")
COUNTS_ONLY_TEXT = ("These calls carry token counts and no Prefixwise verdict. Input that was not read from the "
                    "cache includes first writes and new content, so this is not a count of avoidable tokens and "
                    "no cause is known. Run the calls through Prefixwise for a verdict before changing anything.")
CLEAR_TEXT = "No verdict reviewed here marks tokens avoidable. That does not describe the whole workload."
FIRST_TEXT = "Every judged call was the first of its conversation on its model, so none had anything to reuse yet."
NOTHING_TEXT = "No model call here has a usable verdict or counts to review."
UNDECIDED_TEXT = "There is not enough evidence to rank a cause or rule out avoidable tokens."
IDENTITY_TEXT = ("The gaps above make the identities or parent links unreliable, so a call could be counted "
                 "twice or not at all. Export the file again with each request or span in it once.")
INNERMOST_TEXT = "Only innermost model-call spans are counted: an outer span may report the same tokens."
# Requests (model calls) the review leaves out or cannot judge, by why. Printed as "<why>: N requests."
LEFT_OUT = {
    "failed": "Failed, not covered",
    "dropped": "Left out, the exporter dropped attributes from the span",
    "invalid": "Left out, a count or verdict is incomplete, malformed or contradictory",
    "no_usage": "Not judged, prompt or cached count missing or unverified (unknown is not zero)",
    "zero_usage": "Not judged, zero prompt tokens reported (nothing to weigh)",
    "unjudged": "Not judged, token counts only",
    "undetermined": "Judged, the cause not determined",
}
UNCACHED_WHAT = "input tokens not read from the cache, on model calls without a verdict"

_FORMATS = ("a Prefixwise ledger as JSON Lines (prefixwise export, or a --sink file) or "
            "OpenTelemetry traces as OTLP JSON")


class TraceFileError(ValueError):
    """A file `inspect` cannot read, in a sentence for the person who passed it. It never quotes the file."""


class _Bad(ValueError):
    """What is wrong with the document being read; `load` adds the path and the line."""


def _need(ok, why: str) -> None:
    if not ok:
        raise _Bad(why)


# -- reading the file ---------------------------------------------------------------------

def _read(path: str, max_bytes: int) -> bytes:
    if not 0 < max_bytes < sys.maxsize:
        raise TraceFileError("--max-bytes is outside the range of file sizes")
    try:
        with open(path, "rb") as fh:
            return fh.read(max_bytes + 1)
    except OSError as exc:
        raise TraceFileError(f"cannot read {path}: {exc.strerror or exc}") from None


def _decode(raw: bytes, path: str | None, max_bytes: int, expected: str) -> str:
    if len(raw) > max_bytes:
        if path is None:
            raise TraceFileError(f"input is larger than {max_bytes:,} bytes. Export a shorter window.")
        raise TraceFileError(f"{path} is larger than {max_bytes:,} bytes. Export a shorter window, or raise "
                             "--max-bytes.")
    if raw.startswith(b"SQLite format 3\x00"):
        if path is None:
            raise TraceFileError("expected an export, not a ledger")
        raise TraceFileError(f"{path} is a ledger, not an export of one. Read it with: prefixwise report --ledger "
                             f"{path}")
    path = path or "input"
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise TraceFileError(f"{path} is not UTF-8 text. {expected}.") from None
    if not text.strip():
        raise TraceFileError(f"{path} is empty. {expected}.")
    return text


def _pairs(pairs: list) -> dict:
    out = dict(pairs)
    _need(len(out) == len(pairs), "a key is repeated within one JSON object")
    return out


def _finite(text: str) -> float:
    value = float(text)
    _need(math.isfinite(value), "a number is not finite")
    return value


def _parse(text: str):
    """JSON, refusing what two readers could read two ways: a repeated key, NaN, an infinity."""
    return json.loads(text, object_pairs_hook=_pairs, parse_float=_finite, parse_constant=_finite)


def _documents(text: str, expected: str):
    """(line number, document) for each JSON document in the file: (None, it) when the file is one JSON value,
    else one per non-empty line."""
    try:
        whole = _parse(text)
    except json.JSONDecodeError:
        whole = None  # not one JSON value: JSON Lines
    except _Bad:
        raise
    except ValueError:
        raise _Bad("a JSON number is too large") from None
    except RecursionError:
        raise _Bad("the JSON is nested too deeply") from None
    if whole is not None:
        yield None, whole
        return
    for number, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            doc = _parse(line)
        except _Bad as exc:
            raise _Bad(f"line {number}: {exc}") from None
        except (ValueError, RecursionError):
            raise _Bad(f"line {number} is not valid JSON. {expected}") from None
        yield number, doc


def _facts(record: dict, cause, legit, prompt, cached, avoidable, detail, evidence) -> None:
    """Put a record's verdict and token counts on it. A value of the wrong kind, or counts that contradict each
    other (more cached than prompt tokens, avoidable tokens on a call that is not waste or more of them than
    were uncached), mark the record `invalid`: the review leaves it out and says so, and guesses nothing."""
    ok = True
    if isinstance(cause, str):
        record["cause"] = cause if cause in _CAUSES else MissCause.UNKNOWN.value
    elif cause is not None:
        ok = False
    if isinstance(legit, (bool, int)) and legit in (0, 1):
        record["legit"] = bool(legit)
    elif legit is not None:
        ok = False
    for name, value in (("prompt_tokens", prompt), ("cached_tokens", cached), ("avoidable_tokens", avoidable)):
        if _count(value):
            record[name] = value
        elif value is not None:
            ok = False
    prompt, cached, avoidable = record["prompt_tokens"], record["cached_tokens"], record["avoidable_tokens"]
    if prompt is not None and (cached or 0) + (avoidable or 0) > prompt:
        ok = False
    if avoidable and (record["legit"] is not False or record["cause"] in (
            None, MissCause.NONE.value, MissCause.FIRST_WRITE.value, MissCause.MODEL_SWITCH.value,
            MissCause.BELOW_MIN_PREFIX.value)):
        ok = False
    if (cause is not None or legit is not None) and avoidable is None:
        ok = False
    # The ledger stores a zero even when usage omitted the cached count. A shed row has no
    # flag to tell a measured zero from this placeholder. Never count either as uncached input.
    text = evidence if isinstance(evidence, str) else ""
    shed = detail == "shed_under_load" or text.startswith(SHED_UNDER_LOAD)
    missing = CACHE_NOT_REPORTED in text or NO_CACHED_COUNT in text
    if missing or (shed and cached == 0):
        record["cached_tokens"] = None
    if shed or detail == "usage_only" or text.startswith("not judged:") or (
            cause == MissCause.UNKNOWN.value and missing):
        record["cause"] = None
        if avoidable or legit is not None:
            ok = False
    # Only measured counts can bound a positive claim. Check after excluding placeholder zeros.
    if avoidable and (prompt is None or record["cached_tokens"] is None):
        ok = False
    if cause == MissCause.MODEL_SWITCH.value and record["legit"] is False:
        ok = False
    record["invalid"] = not ok


def _record(layer: str, operation: str, evidence: str, failed: bool, api: str | None = None) -> dict:
    return {"layer": layer, "operation": operation, "evidence": evidence, "api": api, "parent": None,
            "failed": failed, "invalid": False, "dropped": False, "cause": None, "legit": None,
            "prompt_tokens": None, "cached_tokens": None, "avoidable_tokens": None,
            "duration_ns": None, "timing_invalid": False, "siblings_start_ns": None, "reply_ns": None,
            "correct": None}


def _epoch_ns(value) -> int | None:
    """OTLP fixed64. Never round a clock through a float or use an unset (zero) clock as an origin."""
    if isinstance(value, str) and re.fullmatch(r"[1-9][0-9]{0,19}", value):
        value = int(value)
    return value if type(value) is int and 0 < value < 2**64 else None


def _span_start(span: dict, record: dict) -> int | None:
    if "startTimeUnixNano" not in span and "endTimeUnixNano" not in span:
        return None
    start = _epoch_ns(span.get("startTimeUnixNano"))
    end = _epoch_ns(span.get("endTimeUnixNano"))
    if start is None or end is None or end < start:
        record["timing_invalid"] = True
        return None
    record["duration_ns"] = end - start
    return start


def _relative_times(records: list[dict], clocks: list[tuple]) -> None:
    """Resolve only direct, contained links after joining. A bad link does not erase either span's duration."""
    for record, (start, reply) in zip(records, clocks):
        parent = record["parent"]
        if parent is None or start is None or clocks[parent][0] is None:
            continue
        offset = start - clocks[parent][0]
        end = offset + record["duration_ns"]
        limit = records[parent]["duration_ns"]
        if offset >= 0 and end <= limit:
            record["siblings_start_ns"] = offset
            if type(reply) is int and end <= reply <= limit and reply < 2**63:
                record["reply_ns"] = reply


def _request_id(request_id, seen: set, gaps: Counter) -> None:
    if not isinstance(request_id, str) or not request_id.strip():
        gaps["missing_identity"] += 1
    elif request_id in seen:
        gaps["duplicate_id"] += 1
    else:
        seen.add(request_id)


def _priced(value) -> bool:
    # Only retain coverage. Dollar totals belong to the ledger report.
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max


def _task_label(tasks: dict, row: dict) -> None:
    """Group privately. Missing labels add no evidence; conflicting or bad labels keep a task unknown."""
    task = row.get("task_id")
    if not isinstance(task, str) or not task.strip():
        return
    scope = row.get("team"), row.get("project")  # organization is checked across the whole file
    previous, label = tasks.get(task, (scope, None))
    success, source = row.get("task_success"), row.get("task_source")
    # Sinks and exports write booleans as 0/1. Never coerce a string, a float or an HTTP status.
    if (scope != previous or any(v is not None and not isinstance(v, str) for v in scope)
            or any(k in row for k in ("task_status", "task_outcome", "task_outcome_source", "task_success_source"))
            or (source is not None and source not in TASK_SOURCES)
            or (success is not None and (type(success) not in (bool, int) or success not in (0, 1)))):
        label = (None, None)
    elif success is not None or source is not None:
        current = (success, source)
        label = current if label is None or label == current else (None, None)
    tasks[task] = (scope, label)


def _ledger_record(row: dict, seen: set, gaps: Counter) -> dict:
    version = row.get("schema_version")  # None on rows from before schema 3
    _need(version is None or (_count(version) and version >= 1), "schema_version is not a ledger schema")
    _need(version is None or version <= SCHEMA_VERSION,
          f"the row is of ledger schema {version} and this Prefixwise reads up to {SCHEMA_VERSION}: upgrade "
          "Prefixwise")
    _request_id(row.get("request_id"), seen, gaps)
    edge = row.get("edge")
    layer, operation = _EDGES.get(edge.split("/")[0] if valid_edge(edge) else "", ("unknown", "unknown"))
    status = row.get("status")  # None means it succeeded (docs/DATA.md)
    _need(status is None or (_count(status) and 100 <= status <= 599), "status is not an HTTP status")
    api = row.get("api")
    record = _record(layer, operation, "observed" if operation != "unknown" else "unknown",
                     (status or 0) >= 400 or row.get("error") not in (None, "not_recorded"),  # as otel.py reads a row
                     _APIS.get(api) if isinstance(api, str) else None)
    record["priced"] = _priced(row.get("cost"))
    secondary = row.get("secondary_causes")
    record["secondary_retry"] = isinstance(secondary, str) and MissCause.RETRY_REPLAY.value in secondary.split(",")
    latency = row.get("latency_ms")
    if not record["failed"] and latency is not None:
        # Some SDK paths write 0.0 when upstream time is unknown. Only positive observations count.
        if type(latency) not in (int, float) or not 0 <= latency < 2**63 / 1_000_000:
            record["timing_invalid"] = True
        elif latency > 0:
            record["duration_ns"] = round(latency * 1_000_000)
    _facts(record, row["cause"], row.get("legit"), row["prompt_tokens"], row["cached_tokens"],
           row["avoidable_tokens"], row.get("detail"), row.get("evidence"))
    return record


def _attributes(holder: dict, what: str, *, issues=None) -> dict:
    """Read scalars, with doubles restricted to explicit metrics and request settings.
    Reduce the cost and secondary causes to flags; never keep arrays or bytes."""
    items = holder.get("attributes", [])
    # Even an observation-only reader must be able to inspect the container for organization labels.
    _need(isinstance(items, list), f"{what} attributes are not a list")
    out = {}
    for item in items:
        key = item.get("key") if isinstance(item, dict) else None
        if issues is not None:
            if not isinstance(key, str) or not key:
                issues.add("attributes")
                continue
            if key in out and key not in _ORG_KEYS:
                out[key] = _UNREAD  # never select a measurement by attribute order
                continue
        _need(isinstance(key, str) and key not in out, f"{what} attributes are malformed or repeat a key")
        value = item.get("value")
        kind, x = next(iter(value.items())) if isinstance(value, dict) and len(value) == 1 else (None, None)
        if kind == "doubleValue" and (key == generation._CHUNK or key in repeated.DOUBLE_SETTINGS):
            ok = type(x) in (int, float) and -sys.float_info.max <= x <= sys.float_info.max
            out[key] = float(x) if ok else _UNREAD
            continue
        if key == "prefixwise.cost_usd":
            out[key] = kind == "doubleValue" and _priced(x)
            continue
        if key == "prefixwise.cache.secondary_causes":
            values = x.get("values") if kind == "arrayValue" and isinstance(x, dict) else None
            out[key] = (isinstance(values, list) and {"stringValue": MissCause.RETRY_REPLAY.value} in values
                        and all(isinstance(v, dict) and len(v) == 1 and isinstance(v.get("stringValue"), str)
                                for v in values))
            continue
        if kind == "intValue" and isinstance(x, str) and re.fullmatch(r"-?[0-9]{1,20}", x):
            # OTLP JSON writes a 64-bit integer as a string. Require canonical nanoseconds.
            number = int(x)
            canonical = key in ("prefixwise.reply_ns", "prefixwise.process_cpu_ns", "prefixwise.queue_wait_ns",
                                "prefixwise.first_token_ns", "prefixwise.decode_ns", "gen_ai.usage.output_tokens",
                                "gen_ai.request.choice.count")
            x = number if not canonical or str(number) == x else _UNREAD
        if kind == "boolValue":
            ok = isinstance(x, bool)
        else:
            ok = isinstance(x, {"stringValue": str, "intValue": int}.get(kind, ())) and not isinstance(x, bool)
        out[key] = x if ok else _UNREAD
    return out


def _spans(doc: dict, *, check_scope: bool = False):
    """(span, its resource's attributes) for every span of one OTLP document."""
    _need(isinstance(doc["resourceSpans"], list), "resourceSpans is not a list")
    for resource_spans in doc["resourceSpans"]:
        _need(isinstance(resource_spans, dict), "resourceSpans holds something that is not an object")
        resource = resource_spans.get("resource", {})
        _need(isinstance(resource, dict), "a resource is not an object")
        resource = _attributes(resource, "resource")
        scopes = resource_spans.get("scopeSpans", [])
        _need(isinstance(scopes, list), "scopeSpans is not a list")
        for scope in scopes:
            spans = scope.get("spans", []) if isinstance(scope, dict) else None
            _need(isinstance(spans, list), "scopeSpans holds something that is not a list of spans")
            if check_scope:
                metadata = scope.get("scope", {})
                _need(isinstance(metadata, dict), "invalid instrumentation scope")
                _need(not _attributes(metadata, "scope").keys() & _ORG_KEYS,
                      "organization labels must be on the resource or span, not the instrumentation scope")
            for span in spans:
                _need(isinstance(span, dict), "a span is not an object")
                yield span, resource


def _hex_id(value, length: int, what: str) -> str:
    _need(isinstance(value, str) and re.fullmatch(f"[0-9a-fA-F]{{{length}}}", value) and int(value, 16),
          f"a {what} is not {length} hex digits, not all zeros, as OTLP JSON writes ids")
    return value.lower()


def _role(span: dict, attrs: dict) -> tuple[str, str, str]:
    """(layer, operation, how it is known) of a span: "observed" for a span Prefixwise wrote, "inferred" for one
    read from standard attributes, "unknown" when nothing read here says. A provider's name says which API was
    called: it is never read as an SDK, a gateway or an engine."""
    operation = attrs.get("gen_ai.operation.name")
    if operation in _OPERATIONS:
        return _OPERATIONS[operation], operation, "inferred"  # the caller's span: not which backend served it
    if "prefixwise.provider" in attrs or "prefixwise.cache.cause" in attrs:
        return "unknown", "cache", "observed"  # PREFIXWISE_OTEL=cause: the verdict alone, from whichever edge
    if any(isinstance(attrs.get(k), str) and attrs[k] for k in ("gen_ai.provider.name", "gen_ai.system")):
        return "provider", "unknown", "inferred"
    if span.get("kind") in (2, "SPAN_KIND_SERVER"):
        return "unknown", "request", "inferred"  # some server took a request: an app, a gateway or an engine
    return "unknown", "unknown", "unknown"


def _tool_label(record: dict, name, tools: dict, show: bool) -> None:
    """Group locally by exact name, never by a truncated or sanitized prefix."""
    if not isinstance(name, str) or not name.strip():
        return
    number = tools.setdefault(name, len(tools) + 1)
    record["tool"] = f"tool {number}"
    # Explicit opt-in only. Permit identifiers, not paths, messages or common credential formats.
    if (show is True and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]{0,63}", name)
            and not re.match(r"(?i)(pwk_|sk[-_]|gh[pousr]_|github_pat_|xox.-|AKIA|ASIA|AIza|eyJ|hf_)", name)):
        record["tool"] = name


def _status_code(span: dict):
    status = span.get("status", {})
    code = status.get("code", 0) if isinstance(status, dict) else None
    _need((type(code) is int and code in (0, 1, 2)) or code in ("STATUS_CODE_UNSET", "STATUS_CODE_OK",
                                                              "STATUS_CODE_ERROR"), "invalid span status")
    return code


def _span_record(span: dict, attrs: dict, gaps: Counter) -> dict:
    layer, operation, evidence = _role(span, attrs)
    code = _status_code(span)
    _need(_count(span.get("droppedAttributesCount", 0)), "invalid dropped attribute count")
    record = _record(layer, operation, evidence, code in (2, "STATUS_CODE_ERROR") or "error.type" in attrs)
    if operation in _MODEL_CALLS and _count(attrs.get("gen_ai.usage.output_tokens")):
        record["output_tokens"] = attrs["gen_ai.usage.output_tokens"]
    record["priced"] = attrs.get("prefixwise.cost_usd", False)
    record["secondary_retry"] = attrs.get("prefixwise.cache.secondary_causes", False)
    kind = span.get("kind")
    if not span.get("parentSpanId") and (kind == "SPAN_KIND_SERVER" or (type(kind) is int and kind == 2)):
        cpu = attrs.get("prefixwise.process_cpu_ns")
        record["process_cpu_ns"] = cpu if type(cpu) is int and 0 <= cpu < 2**63 else None
    correct = attrs.get("prefixwise.correct")
    if operation == "embeddings" and not record["failed"] and isinstance(correct, bool):
        record["correct"] = correct
    _facts(record, attrs.get("prefixwise.cache.cause"), attrs.get("prefixwise.cache.legit"),
           attrs.get("gen_ai.usage.input_tokens"), attrs.get("gen_ai.usage.cache_read.input_tokens"),
           attrs.get("prefixwise.cache.avoidable_tokens"), attrs.get("prefixwise.cache.detail"),
           attrs.get("prefixwise.cache.evidence"))
    if span.get("droppedAttributesCount"):  # what is missing from it may be a count or the verdict
        record["dropped"] = True
        gaps["dropped_attributes"] += 1
    return record


def _join(records: list[dict], ids: list[tuple], gaps: Counter, *, allow_multiple_roots: bool = False,
          isolate_missing: bool = False) -> int:
    """Give each span the index of its parent, found by trace id and span id only; the number of traces. A
    parent may come after its child or in another resource's batch. Missing or repeated ids and parent loops
    leave a trace unjoined. Multiple roots do too, unless the format permits independent top-level steps.
    Observation-only readers may isolate a missing identity to that step rather than disabling valid links."""
    lookup, unjoined, roots = {}, set(), set()
    for i, (trace, span_id, parent_id) in enumerate(ids):
        if not trace or not span_id:
            gaps["missing_identity"] += 1
            if not isolate_missing:
                unjoined.add(trace)
            continue
        if (trace, span_id) in lookup:
            gaps["duplicate_id"] += 1
            unjoined.add(trace)
        lookup[trace, span_id] = i
        if not parent_id and not allow_multiple_roots:
            if trace in roots:
                gaps["several_roots"] += 1
                unjoined.add(trace)
            roots.add(trace)
    parents = [lookup.get((trace, parent_id)) if parent_id else None for trace, _, parent_id in ids]
    walked = set()
    for i, (trace, _, parent_id) in enumerate(ids):
        if parent_id and parents[i] is None:
            gaps["missing_parent"] += 1
        chain = set()
        while i is not None and i not in walked:
            if i in chain:
                gaps["cycle"] += 1
                unjoined.add(trace)
                break
            chain.add(i)
            i = parents[i]
        walked.update(chain)
    for i, (trace, span_id, _) in enumerate(ids):
        if trace and span_id and trace not in unjoined:
            records[i]["parent"] = parents[i]
    return len({trace for trace, _, _ in ids if trace})


def _regular(info):
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1


def _read_regular(path, *, dir_fd=None) -> bytes:
    """Bounded read of a finished snapshot. Callers check the extra byte and name the input on errors."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(fd)
        if not _regular(before):
            raise OSError
        raw = stream.read(MAX_BYTES + 1)
        if before.st_ctime_ns != os.fstat(fd).st_ctime_ns or len(raw) != min(before.st_size, MAX_BYTES + 1):
            raise OSError
    return raw


def load(path: str, max_bytes: int = MAX_BYTES, max_records: int = MAX_RECORDS, *,
         show_tool_names: bool = False) -> dict:
    """Read one file: {"source": "ledger" or "otlp", "records", "traces", "gaps"}. A record holds its layer and
    operation, its parent's index, verdict, token counts and optional measurements. duration_ns is a span's
    elapsed time or a successful ledger row's positive upstream latency rounded to ns. timing_invalid means a
    malformed duration, not an absent one. siblings_start_ns and explicit reply_ns are offsets from a joined,
    containing parent's start. correct is a reported boolean on a nonfailed embedding call, not independently
    verified. No ids or absolute timestamps are returned. Only show_tool_names permits tool identifiers.
    TraceFileError when the file is neither kind, mixes both, is malformed, is over a limit or names more than
    one organization."""
    return _load_bytes(_read(path, max_bytes), path, max_bytes, max_records, show_tool_names)


def load_bytes(raw: bytes, *, show_tool_names: bool = False) -> dict:
    """Like load(path) for an in-memory export, with the default size and record limits.

    Records are in file order. A parent is a zero-based record index or None (root or not joined).
    Check gaps before interpreting links. By default no ids, timestamps or free text are returned.
    """
    if not isinstance(raw, bytes):
        raise TraceFileError("expected bytes from a trace export")
    return _load_bytes(raw, None, MAX_BYTES, MAX_RECORDS, show_tool_names)


def _load_bytes(raw: bytes, path: str | None, max_bytes: int, max_records: int, show_tool_names: bool,
                *, observe_span=None, documents=_documents) -> dict:
    expected = f"inspect reads {_FORMATS}" if path is not None else f"Expected {_FORMATS}"
    scope_hint = "inspect one scope at a time" if path is not None else "use one scope at a time"
    text = _decode(raw, path, max_bytes, expected)
    hint = ", or raise --max-records" if path is not None else ""
    path = path or "input"
    source, line = None, None
    records, ids, clocks, seen, gaps = [], [], [], set(), Counter()
    scope = None
    groups = repeated.Groups()
    tools = {}
    tasks = {}

    try:
        for line, doc in documents(text, expected):
            kind = None
            if isinstance(doc, dict):
                _need(not ("resourceSpans" in doc and _ROW_KEYS <= doc.keys()),
                      "one document looks like both a ledger row and an OTLP trace")
                kind = "otlp" if "resourceSpans" in doc else "ledger" if _ROW_KEYS <= doc.keys() else None
            if observe_span is not None:
                _need(kind == "otlp", "expected OTLP JSON")
            _need(kind, f"neither a ledger row nor an OTLP trace document. {expected}")
            _need(source in (None, kind), "the file mixes ledger rows and OTLP trace documents")
            source = kind
            items = _spans(doc, check_scope=observe_span is not None) if kind == "otlp" else ((doc, None),)
            for item, resource in items:
                _need(len(records) < max_records, f"more than {max_records:,} records: "
                                                  f"export a shorter window{hint}")
                issues = set() if observe_span is not None else None
                attrs = item if kind == "ledger" else _attributes(item, "span", issues=issues)
                current = {}
                for key in _ORG_KEYS:
                    inherited = (resource or {}).get(key)
                    value = attrs.get(key, inherited)
                    _need(value is None or (isinstance(value, str) and value.strip()),
                          f"{key} is not a nonempty organization label")
                    _need(inherited is None or inherited == value, f"conflicting organization labels ({key})")
                    if value is not None:
                        current[key] = value
                _need(scope is None or current == scope, f"organization labels differ: {scope_hint}")
                scope = current
                if kind == "ledger":
                    gaps["flat_ledger"] += 1
                    record = _ledger_record(item, seen, gaps)
                    _task_label(tasks, item)
                    record.update(generation.read_ledger(item))
                elif observe_span is not None:
                    record, identity = observe_span(item, attrs, gaps, issues)
                    ids.append(identity)
                    clocks.append((_span_start(item, record), None))
                else:
                    # A second span can carry the same verdict even when both span ids are unique.
                    if "prefixwise.request_id" in attrs:
                        _request_id(attrs["prefixwise.request_id"], seen, gaps)
                    parent_id = item.get("parentSpanId", "")
                    ids.append((_hex_id(item["traceId"], 32, "trace id") if "traceId" in item else None,
                                _hex_id(item["spanId"], 16, "span id") if "spanId" in item else None,
                                "" if parent_id == "" else _hex_id(parent_id, 16, "parent span id")))
                    record = _span_record(item, attrs, gaps)
                    if record["operation"] == "execute_tool":
                        _tool_label(record, attrs.get("gen_ai.tool.name"), tools, show_tool_names)
                    record.update(generation.read_span(item, attrs))
                    record.update(groups.read_span(item, attrs))
                    clocks.append((_span_start(item, record), attrs.get("prefixwise.reply_ns")))
                if record["operation"] == "unknown":
                    gaps["unknown_operation"] += 1
                records.append(record)
    except _Bad as exc:
        where = f" line {line}" if line and not str(exc).startswith("line ") else ""
        raise TraceFileError(f"{path}{where}: {exc}.") from None
    if not records:
        raise TraceFileError(f"{path} holds no span.")
    traces = _join(records, ids, gaps, isolate_missing=observe_span is not None)
    _relative_times(records, clocks)
    loaded = {"source": source, "records": records, "traces": traces, "gaps": gaps}
    if tasks:
        loaded["outcomes"] = metrics.outcome_counts(Counter(label or (None, None) for _, label in tasks.values()))
    return loaded


# -- the graph ----------------------------------------------------------------------------

def graph(loaded: dict) -> dict:
    """The calls in the file as groups of (layer, operation, how it is known: _role) and the direct parent links
    between them, counted. A link is a parent span id, not a network hop. A ledger row is in two groups: the
    edge that recorded it, and the model API its `api` names (inferred: the row does not show which backend
    served it), so group counts can add up to more than the records."""
    records = loaded["records"]
    groups = [(r["layer"], r["operation"], r["evidence"]) for r in records]
    counts = Counter(groups)
    counts.update(("provider", r["api"], "inferred") for r in records if r["api"])
    index = {group: i for i, group in enumerate(sorted(counts))}
    links = Counter((index[groups[r["parent"]]], index[groups[i]])
                    for i, r in enumerate(records) if r["parent"] is not None)
    seen = {layer for layer, _, _ in counts}
    return {"records": len(records), "traces": loaded["traces"], "linked": sum(links.values()),
            "nodes": [{"layer": layer, "operation": operation, "evidence": evidence,
                       "count": counts[layer, operation, evidence]} for layer, operation, evidence in index],
            "edges": [{"from": a, "to": b, "count": n} for (a, b), n in sorted(links.items())],
            "layers_seen": [layer for layer in LAYERS if layer in seen],
            "layers_not_seen": [layer for layer in LAYERS if layer not in seen],
            "gaps": [{"gap": gap, "count": loaded["gaps"][gap], "what": what}
                     for gap, what in GAP_PLAIN.items() if loaded["gaps"][gap]]}


# -- the review ---------------------------------------------------------------------------

def _model_calls(loaded: dict) -> tuple[list[dict], bool]:
    """The records the review reads, each model call once, and whether any span was passed over for the one
    inside it. A ledger row is one call. Among spans: a model-call span with no model-call span below it (an
    instrumented client around the Prefixwise proxy reports the same tokens twice), and a `prefixwise.cache`
    span (PREFIXWISE_OTEL=cause), which is one call's verdict."""
    records = loaded["records"]
    if loaded["source"] == "ledger":
        return records, False
    calls = {i for i, r in enumerate(records) if r["operation"] in _MODEL_CALLS or r["operation"] == "cache"}
    around, walked = set(), set()
    for i in calls:
        parent = records[i]["parent"]
        while parent is not None and parent not in walked:  # (no loops: a trace with one is not joined)
            walked.add(parent)
            if parent in calls:
                around.add(parent)
            parent = records[parent]["parent"]
    return [records[i] for i in calls - around], bool(around)


def review(loaded: dict) -> dict:
    """What the file supports saying about cache misses. `status`:

    - `review`: verdicts in the file mark tokens avoidable. `findings` lists each such cause with its requests
      and tokens, in the report's order by tokens (findings.ranked) and with its words for the cause and the fix.
      The order says what to test first; it is not a saving.
    - `observe`: token counts without a verdict (one finding: input not read from the cache, with no cause and
      no fix), or every call judged and nothing avoidable (no finding).
    - `abstain`: neither, and `notes` says why.

    `requests` counts the model calls read (`read`), those with a verdict (`judged`) and those left out or not
    judged, by why (LEFT_OUT); `notes` says the same in sentences."""
    return review_with_usage(loaded)[0]


def _left_out(r: dict) -> str | None:
    return "failed" if r["failed"] else "dropped" if r["dropped"] else "invalid" if r["invalid"] else None


# Exported labels alone do not say whether an engine event confirmed the verdict.
_PLACEMENT = {MissCause.EVICTED.value: "the verdict reports an eviction",
              MissCause.ROUTING_MISS.value: "the verdict reports a routing miss"}


def review_with_usage(loaded: dict) -> tuple[dict, dict]:
    """Review and paired usage on the very same model calls. Verdict-only spans need not carry usage."""
    usage = {"measured": 0, "prompt_tokens": None, "cached_tokens": None, "uncached_tokens": None}
    gaps = loaded["gaps"]
    out = {"status": ABSTAIN, "requests": {"read": 0, "judged": 0, **dict.fromkeys(LEFT_OUT, 0)},
           "findings": [], "notes": []}
    if any(gaps[g] for g in _UNJOINED):
        out["notes"] = [IDENTITY_TEXT]
        return out, usage
    records, passed_over = _model_calls(loaded)
    n = out["requests"]
    n["read"] = len(records)
    waste: dict[str, dict] = {}
    starts = uncached = unjudged_prompt = total_prompt = total_cached = 0
    for r in records:
        left_out = _left_out(r)
        if left_out:
            n[left_out] += 1
            continue
        prompt, cached = r["prompt_tokens"], r["cached_tokens"]
        if prompt is not None and prompt > 0 and cached is not None:
            usage["measured"] += 1
            total_prompt += prompt
            total_cached += cached
        if r["cause"] is None:  # no verdict: counts at most
            if prompt is None or cached is None:
                n["no_usage"] += 1
            elif not prompt:
                n["zero_usage"] += 1
            else:
                n["unjudged"] += 1
                unjudged_prompt += prompt
                uncached += prompt - cached
            continue
        n["judged"] += 1
        if r["cause"] == MissCause.UNKNOWN.value:
            n["undetermined"] += 1
        elif r["avoidable_tokens"]:  # (waste only: _facts)
            cause = r["cause"]
            row = waste.setdefault(cause, {"support": REVIEW, "cause": cause, "requests": 0,
                                           "what": _PLACEMENT.get(cause, CAUSE_PLAIN[cause]),
                                           "avoidable_tokens": 0, "fix": FIX_PLAIN.get(cause)})
            row["requests"] += 1
            row["avoidable_tokens"] += r["avoidable_tokens"]
        elif r["cause"] in (MissCause.FIRST_WRITE.value, MissCause.MODEL_SWITCH.value):
            starts += 1
    notes = [f"{why}: {_n(n[k], 'request')}." for k, why in LEFT_OUT.items() if n[k]]
    if passed_over:
        notes.append(INNERMOST_TEXT)
    open_questions = sum(n[k] for k in LEFT_OUT if k != "failed")
    if waste:
        out["status"] = REVIEW
        out["findings"] = ranked({"waste": [waste[cause] for cause in sorted(waste)]})
        notes = [RANKED_TEXT, SCOPE_TEXT, *notes]
        if waste.keys() & _PLACEMENT.keys():
            notes.append("Routing and eviction labels may be inferred. Check the original ledger report or engine "
                         "events for confirmation; these labels do not establish memory pressure.")
    elif n["unjudged"]:
        out["status"] = OBSERVE
        out["findings"] = [{"support": OBSERVE, "cause": None, "what": UNCACHED_WHAT, "requests": n["unjudged"],
                            "uncached_tokens": uncached, "prompt_tokens": unjudged_prompt, "fix": None}]
        notes = [COUNTS_ONLY_TEXT, *notes]
    elif not n["judged"] and not open_questions:
        notes = [NOTHING_TEXT, *notes]
    elif n["judged"] and starts == n["judged"]:
        notes = [FIRST_TEXT, *notes]
    elif not open_questions:
        out["status"] = OBSERVE
        notes = [CLEAR_TEXT, *notes]
    else:
        notes = [UNDECIDED_TEXT, *notes]
    out["notes"] = notes
    if usage["measured"]:
        usage.update(prompt_tokens=total_prompt, cached_tokens=total_cached, uncached_tokens=total_prompt - total_cached)
    return out, usage


def inspect_file(path: str, max_bytes: int = MAX_BYTES, max_records: int = MAX_RECORDS) -> dict:
    """`prefixwise inspect PATH` as data, with outcome counts when tasks are identified."""
    loaded = load(path, max_bytes, max_records)
    report = {"source": loaded["source"], "graph": graph(loaded), "review": review(loaded)}
    if "outcomes" in loaded:
        report["outcomes"] = loaded["outcomes"]
    return report


# -- in the terminal ----------------------------------------------------------------------

def _n(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def render(report: dict) -> str:
    sections = [render_graph(report)]
    if "outcomes" in report:
        sections.append(metrics.render_outcomes(report["outcomes"]))
    return "\n\n".join([*sections, render_review(report["review"])])


def render_graph(report: dict) -> str:
    g = report["graph"]
    if report["source"] == "ledger":
        lines = [f"Ledger export: {_n(g['records'], 'row')}"]
    else:
        lines = [f"OpenTelemetry traces: {_n(g['records'], 'span')} in {_n(g['traces'], 'trace')}, "
                 f"{g['linked']:,} linked to a parent in this file"]
    names = [f"{node['layer']} / {node['operation']}" for node in g["nodes"]]
    width = max(len(name) for name in names)
    lines += ["", "Calls (layer / operation, records, how it is known)"]
    lines += [f"  {name:<{width}}  {node['count']:>7,}  {node['evidence']}" for name, node in zip(names, g["nodes"])]
    if g["edges"]:
        lines.append("Links (a span to its direct children, by span id)")
        links = [f"{names[e['from']]} -> {names[e['to']]}" for e in g["edges"]]
        lines += [f"  {link:<{max(map(len, links))}}  {e['count']:>7,}" for link, e in zip(links, g["edges"])]
    if g["layers_not_seen"]:
        lines.append(f"Layers not seen: {', '.join(g['layers_not_seen'])}. Not seen in this file is not the same "
                     "as absent.")
    if g["gaps"]:
        lines.append("Gaps")
        lines += [f"  {gap['what']}: {gap['count']:,}" for gap in g["gaps"]]
    return "\n".join(lines)


def render_review(r: dict, *, show_codes: bool = False) -> str:
    lines = [f"Cache review: {r['status'].upper()}"]
    for i, f in enumerate(r["findings"], 1):
        if f["support"] == REVIEW:
            code = f"{f['cause']}: " if show_codes else ""
            lines.append(f"  {i}. {code}{f['what']} ({_n(f['requests'], 'request')}, {f['avoidable_tokens']:,} tokens "
                         "marked avoidable)")
            if f["fix"]:
                lines.append(f"     To test: {f['fix']}")
        else:
            lines.append(f"  {f['uncached_tokens']:,} of {f['prompt_tokens']:,} {f['what']} "
                         f"({_n(f['requests'], 'request')})")
    lines += [f"  {note}" for note in r["notes"]]
    return "\n".join(lines)
