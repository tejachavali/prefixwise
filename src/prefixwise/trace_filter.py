"""A local structural copy. Build new records, never edit and re-serialize the source."""

from __future__ import annotations

import json
from pathlib import Path

from . import registry, trace_file as trace
from .next_step import _count
from .trace_file import TraceFileError


# No pass-through dictionaries. In particular, evidence and detail may be free text:
# use only the reader's conclusions about unjudged calls and placeholder zeroes.
_CACHE = {"prompt_tokens": "gen_ai.usage.input_tokens", "cached_tokens": "gen_ai.usage.cache_read.input_tokens",
          "avoidable_tokens": "prefixwise.cache.avoidable_tokens", "cause": "prefixwise.cache.cause",
          "legit": "prefixwise.cache.legit"}
_EDGES = {operation: edge for edge, (_, operation) in trace._EDGES.items()}


def _aliases(values, pattern, *, forbidden=None):
    """First-seen ordinals. Skip even accidental matches with input ids."""
    ids = dict.fromkeys(values)
    if forbidden is None:
        forbidden = ids
    number = 0
    for key in ids:
        number += 1
        while pattern.format(number) in forbidden:
            number += 1
        ids[key] = pattern.format(number)
    return ids


def _ledger(rows, records):
    ids = _aliases((r["request_id"] for r in rows), "call-{}")
    for row, record in zip(rows, records):
        out = {key: record[key] for key in _CACHE}
        out["request_id"] = ids[row["request_id"]]
        if record["api"]:
            out["api"] = record["api"]
        if record["operation"] in _EDGES:
            out["edge"] = _EDGES[record["operation"]]
        if row.get("status") is not None:  # HTTP status validated by _ledger_record
            out["status"] = row["status"]
        if record["failed"] and out.get("status", 0) < 400:
            out["error"] = "failed"
        if record["duration_ns"] is not None:
            # Validated positive latency. Rounding it back through ns could produce a placeholder zero.
            out["latency_ms"] = row["latency_ms"]
        if row.get("completion_tokens") is not None:
            if not _count(row["completion_tokens"]):
                raise TraceFileError("invalid output count")
            out["completion_tokens"] = row["completion_tokens"]
        yield out


def _attribute(key, value):
    kind = {int: "intValue", bool: "boolValue", str: "stringValue"}[type(value)]
    return {"key": key, "value": {kind: str(value) if kind == "intValue" else value}}


def _otlp(spans, records):
    traces = _aliases((s["traceId"].lower() for s in spans), "aaaaaaaaaaaaaaaaaaaaaaaa{:08x}")
    # Span ids need only be unique *within* the source trace. Keep absent parents absent.
    links = [(s["traceId"].lower(), s["spanId"].lower(), s.get("parentSpanId", "").lower()) for s in spans]
    keys = [(t, v) for t, span, parent in links for v in (span, parent) if v]
    ids = _aliases(keys, "ffffffff{:08x}", forbidden={v for _, v in keys})
    origins, tools = {}, {}
    for (key, _, _), span in zip(links, spans):
        start = trace._epoch_ns(span.get("startTimeUnixNano"))
        if start is not None:
            origins[key] = min(origins.get(key, start), start)
    for (key, ident, parent), span, record in zip(links, spans, records):
        attrs = {name: record[k] for k, name in _CACHE.items() if record[k] is not None}
        out = {"traceId": traces[key], "spanId": ids[key, ident]}
        if parent:
            out["parentSpanId"] = ids[key, parent]
        if record["duration_ns"] is not None:
            # OTLP treats zero as missing, so start each local clock at one nanosecond.
            start = trace._epoch_ns(span["startTimeUnixNano"]) - origins[key] + 1
            out.update(startTimeUnixNano=str(start), endTimeUnixNano=str(start + record["duration_ns"]))
        if record["reply_ns"] is not None:
            attrs["prefixwise.reply_ns"] = record["reply_ns"]
        if record["dropped"]:
            out["droppedAttributesCount"] = span["droppedAttributesCount"]
        code = span.get("status", {}).get("code")  # validated OTLP enum, never its message
        if record["failed"] or code is not None:
            out["status"] = {"code": 2 if record["failed"] else code}
        op = record["operation"]
        if op in trace._OPERATIONS:
            attrs["gen_ai.operation.name"] = op
        elif op == "request":
            out["kind"] = 2
        elif op == "cache" and record["cause"] is None:
            # Failed and unclassified cause-mode calls have no verdict. The reader
            # recognizes their role by key presence alone, not a provider name.
            attrs["prefixwise.provider"] = ""
        if "tool" in record:
            local = tools.setdefault(key, {})
            attrs["gen_ai.tool.name"] = local.setdefault(record["tool"], f"tool {len(local) + 1}")
        if "output_tokens" in record:
            attrs["gen_ai.usage.output_tokens"] = record["output_tokens"]
        elif op in trace._MODEL_CALLS and any(a["key"] == "gen_ai.usage.output_tokens"
                                              for a in span.get("attributes", [])):
            raise TraceFileError("invalid output count")
        out["attributes"] = [_attribute(k, v) for k, v in attrs.items()]
        yield out


def _lines(raw):
    loaded = trace.load_bytes(raw)
    records = loaded["records"]
    if any(loaded["gaps"][gap] for gap in trace._UNJOINED):
        raise TraceFileError("ambiguous or missing identities")
    if any(r["invalid"] or r["timing_invalid"] for r in records):
        raise TraceFileError("invalid counts, verdict or timing")
    # Same immutable bytes, never reopen the path. Recover only the join keys, clocks
    # and validated enums omitted from the reader's public, id-free result.
    docs = (doc for _, doc in trace._documents(raw.decode("utf-8-sig"), trace._FORMATS))
    if loaded["source"] == "ledger":
        output = _ledger(list(docs), records)
    else:
        spans = [span for doc in docs for span, _ in trace._spans(doc)]
        output = [{"resourceSpans": [{"scopeSpans": [{"spans": list(_otlp(spans, records))}]}]}]
    for item in output:
        yield (json.dumps(item, separators=(",", ":")) + "\n").encode()


def filter_bytes(raw: bytes) -> bytes:
    """Build a structural OTLP or ledger export in memory, or raise TraceFileError.

    Only for one scope. Counts, timings and call patterns remain identifying.
    Input and output must both satisfy the trace reader's default limits.
    """
    if type(raw) is not bytes:
        raise TraceFileError("expected bytes from a trace export")
    try:
        result = b"".join(_lines(raw))
        trace.load_bytes(result)
        return result
    except (ValueError, OverflowError, RecursionError):
        # Reader errors can include e.g. a supplied schema number. Don't chain them.
        pass
    raise TraceFileError("cannot filter export; check format, scope, identities, measurements and size")


def register(path, directory, app):
    """Hand only the completed structural copy to the registry. Never quote paths or data."""
    try:
        source = Path(path)
        with registry._directory(source.parent) as parent:
            raw = trace._read_regular(source.name, dir_fd=parent)
        registry._register(directory, app, [filter_bytes(raw)])
        return
    except (OSError, TypeError, ValueError, OverflowError, RecursionError):
        pass
    raise TraceFileError("cannot save copy; check the single-scope export, registry and new app name")
