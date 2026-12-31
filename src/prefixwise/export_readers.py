"""Local, observation-only import of OpenInference and Langfuse JSON bytes."""

from __future__ import annotations

import base64
import re
from collections import Counter
from datetime import datetime, timezone

from . import trace_file as trace
from .next_step import _count
from .trace_file import TraceFileError, _need

_OPERATIONS = {"LLM": "model_call", "TOOL": "execute_tool", "AGENT": "invoke_agent", "CHAIN": "chain",
               "EMBEDDING": "embeddings", "RETRIEVER": "retrieval", "RERANKER": "rerank",
               "GUARDRAIL": "guardrail", "EVALUATOR": "evaluator", "UNKNOWN": "unknown"}


def _label(value):
    _need(isinstance(value, str) and value.strip(), "expected a nonblank label")
    return value


def _documents(text, expected):
    """An array of export batches can use protobuf JSON byte IDs. Normalize in memory, without re-encoding."""
    for line, value in trace._documents(text, expected):
        if not isinstance(value, list):
            yield line, value
            continue
        _need(line is None and value, "expected a single nonempty array of OTLP documents")
        encoded = None
        remaining = trace.MAX_RECORDS
        for doc in value:
            _need(isinstance(doc, dict) and "resourceSpans" in doc, "expected an OTLP document in each batch")
            for span, _ in trace._spans(doc):
                _need(remaining > 0, "too many records to normalize")
                remaining -= 1
                for key, size in (("traceId", 16), ("spanId", 8), ("parentSpanId", 8)):
                    ident = span.get(key, "")
                    if key == "parentSpanId" and ident == "":
                        continue
                    _need(isinstance(ident, str), "expected a string ID")
                    is_bytes = len(ident) != 2 * size  # the shared reader checks hex syntax and nonzero IDs
                    _need(encoded is None or encoded == is_bytes, "mixed ID encodings")
                    encoded = is_bytes
                    if encoded:
                        _need(len(ident) == 4 * ((size + 2) // 3), "invalid protobuf ID length")
                        try:
                            data = base64.b64decode(ident, validate=True)
                        except ValueError:
                            raise trace._Bad("invalid protobuf ID") from None
                        _need(len(data) == size and base64.b64encode(data).decode() == ident,
                              "noncanonical protobuf ID")
                        span[key] = data.hex()
            yield None, doc


def _step(native, kind, failed):
    # Allowlist fields shared by all formats. Never return an input object or a native verdict.
    row = {k: native[k] for k in ("parent", "dropped", "duration_ns", "timing_invalid", "siblings_start_ns",
                                  "prompt_tokens", "cached_tokens")}
    row.update(kind=kind, operation=_OPERATIONS.get(kind, "unknown"), failed=failed, model=None, tool=None,
               output_tokens=None, total_tokens=None, cache_write_tokens=None)
    return row


def _observe(span, attrs, gaps):
    kind = None
    if "openinference.span.kind" in attrs:
        kind = _label(attrs["openinference.span.kind"])
        if kind not in _OPERATIONS:
            kind = "UNKNOWN"
    # Only pass measured OpenInference fields into the native status and count checks. In
    # particular, do not read a verdict, a provider marker or an identity from custom fields.
    measured = {}
    if "error.type" in attrs:
        measured["error.type"] = _label(attrs["error.type"])
    if kind == "LLM":
        for source, target in (("prompt", "input_tokens"), ("prompt_details.cache_read", "cache_read.input_tokens")):
            if "llm.token_count." + source in attrs:
                measured["gen_ai.usage." + target] = attrs["llm.token_count." + source]
    native = trace._span_record(span, measured, gaps)
    _need(not native["invalid"], "invalid OpenInference input or cache count")
    code = span.get("status", {}).get("code", 0)
    ok = code in (1, "STATUS_CODE_OK")
    _need(not (ok and native["failed"]), "error conflicts with OK status")
    failed = native["failed"] if ok or native["failed"] else None
    row = _step(native, kind, failed)
    if kind == "TOOL" and "tool.name" in attrs:
        row["tool"] = _label(attrs["tool.name"])
    model_key = {"LLM": "llm.model_name", "EMBEDDING": "embedding.model_name"}.get(kind)
    if model_key in attrs:
        row["model"] = _label(attrs[model_key])
    if kind == "LLM":
        for source, target in (("completion", "output_tokens"), ("total", "total_tokens"),
                               ("prompt_details.cache_write", "cache_write_tokens")):
            value = attrs.get("llm.token_count." + source)
            _need(value is None or _count(value), "invalid OpenInference token count")
            row[target] = value
        prompt, output, total = row["prompt_tokens"], row["output_tokens"], row["total_tokens"]
        cache = (row["cached_tokens"] or 0) + (row["cache_write_tokens"] or 0)
        if row["cache_write_tokens"] is not None and prompt is not None:
            _need(cache <= prompt, "cache reads and writes exceed input")
        if total is not None:
            minimum = (prompt if prompt is not None else cache) + (output or 0)
            _need(minimum <= total and (prompt is None or output is None or minimum == total),
                  "inconsistent OpenInference total")
    return row


_STAMP = re.compile(r"([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})"
                    r"(?:\.([0-9]{1,9}))?(Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])")


def _timestamp(value):
    """Parse offset-qualified clocks without rounding fractional seconds through a float."""
    match = _STAMP.fullmatch(value) if isinstance(value, str) else None
    if not match:
        return None
    stamp, fraction, zone = match.groups()
    try:
        when = datetime.fromisoformat(stamp + ("+00:00" if zone == "Z" else zone))
    except ValueError:
        return None
    delta = when - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (delta.days * 86400 + delta.seconds) * 10**9 + int((fraction or "").ljust(9, "0"))


def _interval(start, end, row):
    """An explicit ISO clock can be at or before the epoch, unlike an OTLP fixed64 clock."""
    if start is None and end is None:
        return None
    start_ns, end_ns = _timestamp(start), _timestamp(end)
    if start_ns is None or end_ns is None or end_ns < start_ns:
        row["timing_invalid"] = True
        return None
    row["duration_ns"] = end_ns - start_ns
    return start_ns


def _langfuse_usage(obs):
    """Legacy amounts constrain the disjoint detail buckets, never supply a missing measurement."""
    usage = obs.get("usage")
    if not isinstance(usage, dict) or usage.get("unit") != "TOKENS":
        return None, None, None, None
    details = obs.get("usageDetails")
    if details is None:
        details = {}
    _need(isinstance(details, dict) and all(_count(n) for n in details.values()), "invalid Langfuse token count")

    def check(key, measured):
        legacy = usage.get(key)
        _need(legacy is None or _count(legacy), "invalid Langfuse usage")
        # Zeros in the legacy fields can be defaults, unlike explicit zeros in usageDetails.
        _need(not legacy or measured is None or legacy == measured, "conflicting Langfuse usage")
        return legacy or measured

    unknown = not details.keys() <= {"input", "input_cached_tokens", "output", "output_reasoning_tokens", "total"}

    def side(key, part):
        # Without the base bucket, the part is only a lower bound. An unrecognized bucket
        # could belong to either side, so neither side is a usable measurement in that case.
        minimum = details.get(key, 0) + details.get(part, 0)
        measured = minimum if key in details and not unknown else None
        amount = check(key, measured)
        _need(_count(minimum) and (amount is None or minimum <= amount), "inconsistent Langfuse token buckets")
        return measured, amount, minimum if amount is None else amount

    prompt, sent, min_input = side("input", "input_cached_tokens")
    output, generated, min_output = side("output", "output_reasoning_tokens")
    total = check("total", details.get("total"))
    if sent is not None and generated is not None:
        _need(total is None or sent + generated == total, "inconsistent Langfuse total")
        total = sent + generated  # validation only
    if total is not None:
        subtotal = sum(n for key, n in details.items() if key != "total")
        _need(max(subtotal, min_input + min_output) <= total, "token buckets exceed total")
    if unknown:
        return None, None, None, None
    return prompt, details.get("input_cached_tokens"), output, details.get("total")


def _langfuse(doc):
    _need(isinstance(doc, dict) and ("observations" in doc) != ("data" in doc), "expected a Langfuse export")
    page = "data" in doc
    if page:
        meta = doc.get("meta")
        _need(doc.keys() == {"data", "meta"} and isinstance(meta, dict) and meta.keys() <= {"cursor", "comment"}
              and meta.get("cursor") is None and meta.get("comment") is None, "expected a complete v2 observations page")
        observations = doc["data"]
    else:
        _need(not doc.keys() & {"resourceSpans", "meta", "cursor", "nextCursor", "hasMore", "page", "totalPages"},
              "expected a single complete Langfuse trace")
        trace_id = _label(doc.get("id"))
        observations = doc["observations"]
    _need(isinstance(observations, list) and 0 < len(observations) <= trace.MAX_RECORDS,
          "expected a nonempty list of observations within the record limit")
    rows, ids, clocks, gaps = [], [], [], Counter()
    scope = None
    for obs in observations:
        _need(isinstance(obs, dict), "expected observation objects")
        if page:
            _need({"parentObservationId", "startTime", "endTime", "projectId"} <= obs.keys(), "missing v2 core fields")
            trace_id = _label(obs.get("traceId"))
        else:
            _need(obs.get("traceId", trace_id) == trace_id, "observation does not belong to the trace")
        current = {}
        for key in ("projectId", "environment"):
            if key in obs or key in doc:
                current[key] = _label(obs.get(key, doc.get(key)))
                _need(doc.get(key, current[key]) == current[key], "observation scope conflicts with the trace")
        _need(scope is None or current == scope, "observation scopes differ")
        scope = current
        parent = obs.get("parentObservationId")
        ids.append((trace_id, _label(obs.get("id")), None if parent is None else _label(parent)))
        level = obs.get("level")
        _need(level in (None, "ERROR", "DEFAULT", "DEBUG", "WARNING"), "invalid observation level")
        kind = _label(obs.get("type"))
        if kind == "GENERATION":
            kind = "LLM"
        elif kind not in ("CHAIN", "AGENT", "TOOL", "RETRIEVER", "EMBEDDING", "GUARDRAIL", "EVALUATOR", "SPAN", "EVENT"):
            kind = "UNKNOWN"
        native = trace._record("unknown", _OPERATIONS.get(kind, "unknown"), "unknown", level == "ERROR")
        output = total = None
        if kind == "LLM" and not page:
            prompt, cached, output, total = _langfuse_usage(obs)
            trace._facts(native, None, None, prompt, cached, None, None, None)
            _need(not native["invalid"], "invalid Langfuse input or cache count")
        row = _step(native, kind, None if level is None else native["failed"])
        row.update(output_tokens=output, total_tokens=total)
        if kind in ("LLM", "EMBEDDING") and obs.get("model") is not None:
            row["model"] = _label(obs["model"])
        if row["operation"] == "unknown":
            gaps["unknown_operation"] += 1
        clocks.append((_interval(obs.get("startTime"), obs.get("endTime"), row), None))
        rows.append(row)
    traces = trace._join(rows, ids, gaps, allow_multiple_roots=True)
    trace._relative_times(rows, clocks)
    return dict(source="langfuse", records=rows, traces=traces, gaps=gaps)


def load_bytes(raw: bytes, *, format: str) -> dict:
    """Return observations, not judgments. Explicit model names may be sensitive. See docs/export-readers.md."""
    if type(format) is not str or format not in ("openinference", "langfuse") or not isinstance(raw, bytes):
        raise TraceFileError("expected bytes and format='openinference' or 'langfuse'")
    if format == "langfuse":
        expected = "expected a single Langfuse JSON object"
        text = trace._decode(raw, None, trace.MAX_BYTES, expected)
        try:
            return _langfuse(trace._parse(text))
        except trace._Bad as exc:
            raise TraceFileError(str(exc)) from None
        except (ValueError, RecursionError):
            raise TraceFileError(expected) from None
    result = trace._load_bytes(raw, None, trace.MAX_BYTES, trace.MAX_RECORDS, False,
                               observe_span=_observe, documents=_documents)
    rows = result["records"]
    if not any(row["kind"] is not None for row in rows):
        raise TraceFileError("expected at least one openinference.span.kind")
    names = sorted({r["tool"] for r in rows if r["tool"] is not None})
    aliases = {name: f"tool {number}" for number, name in enumerate(names, 1)}
    for row in rows:
        row["kind"] = row["kind"] or "UNKNOWN"
        row["tool"] = aliases.get(row["tool"])
    result["source"] = format
    return result
