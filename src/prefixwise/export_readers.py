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
                    ident = span.get(key)
                    if not isinstance(ident, str):
                        continue
                    is_bytes = len(ident) == 4 * ((size + 2) // 3)
                    try:
                        if is_bytes:
                            data = base64.b64decode(ident, validate=True)
                            if len(data) != size or base64.b64encode(data).decode() != ident:
                                continue
                            span[key] = data.hex()
                        trace._hex_id(span[key], 2 * size, key)
                    except ValueError:
                        continue  # malformed IDs are isolated on the step; they cannot select an encoding
                    _need(encoded is None or encoded == is_bytes, "mixed ID encodings")
                    encoded = is_bytes
            yield None, doc


def _text(value, issues, field):
    if isinstance(value, str) and value.strip():
        return value
    issues.add(field)
    return None


def _number(value, issues, field):
    if value is None or _count(value):
        return value
    issues.add(field)
    return None


def _step(kind, failed, issues):
    # No identifier, payload or verdict fields cross this boundary.
    return dict(kind=kind, operation=_OPERATIONS.get(kind, "unknown"), parent=None, failed=failed,
                model=None, tool=None, dropped=False, duration_ns=None, timing_invalid=False,
                siblings_start_ns=None, prompt_tokens=None, cached_tokens=None, output_tokens=None,
                total_tokens=None, cache_write_tokens=None, issues=issues)


def _usage(row, prompt, cached, output, total, written=None):
    """Retain independent measurements. Never infer a component from a total or use a custom verdict."""
    issues = row["issues"]
    native = trace._record("unknown", "unknown", "unknown", False)
    trace._facts(native, None, None, prompt, cached, None, None, None)
    for field, value in (("prompt_tokens", prompt), ("cached_tokens", cached)):
        if value is not None and native[field] is None:
            issues.add(field)
    prompt, cached = native["prompt_tokens"], native["cached_tokens"]
    if native["invalid"] and prompt is not None and cached is not None:
        issues.add("cached_tokens")  # more read than sent
        cached = None
    output = _number(output, issues, "output_tokens")
    written = _number(written, issues, "cache_write_tokens")
    total = _number(total, issues, "total_tokens")
    if prompt is not None and written is not None and written + (cached or 0) > prompt:
        if written <= prompt:  # the two parts cannot both be correct
            issues.add("cached_tokens")
            cached = None
        issues.add("cache_write_tokens")
        written = None
    minimum = (prompt if prompt is not None else (cached or 0) + (written or 0)) + (output or 0)
    if total is not None and (minimum > total or (prompt is not None and output is not None and minimum != total)):
        issues.add("total_tokens")
        total = None
    row.update(prompt_tokens=prompt, cached_tokens=cached, output_tokens=output, total_tokens=total,
               cache_write_tokens=written)


def _observe(span, attrs, gaps, issues):
    kind = None
    if "openinference.span.kind" in attrs:
        kind = _text(attrs["openinference.span.kind"], issues, "kind")
        if kind not in _OPERATIONS:
            kind = "UNKNOWN"
    try:
        code = trace._status_code(span)
    except trace._Bad:
        issues.add("failed")
        code = None
    ok = code in (1, "STATUS_CODE_OK")
    error = "error.type" in attrs and _text(attrs["error.type"], issues, "failed") is not None
    # A malformed signal cannot cancel an independent, valid one. Only valid signals can conflict.
    if ok and error:
        issues.add("failed")
        failed = None
    elif error or code in (2, "STATUS_CODE_ERROR"):
        failed = True
    else:
        failed = False if ok else None
    row = _step(kind, failed, issues)
    dropped = span.get("droppedAttributesCount", 0)
    if not _count(dropped) or dropped >= 2**32:  # OTLP droppedAttributesCount is uint32
        issues.add("dropped")
        row["dropped"] = None
    elif dropped:
        row["dropped"] = True
        gaps["dropped_attributes"] += 1
    if kind == "TOOL" and "tool.name" in attrs:
        row["tool"] = _text(attrs["tool.name"], issues, "tool")
    model_key = {"LLM": "llm.model_name", "EMBEDDING": "embedding.model_name"}.get(kind)
    if model_key in attrs:
        row["model"] = _text(attrs[model_key], issues, "model")
    if kind == "LLM":
        _usage(row, attrs.get("llm.token_count.prompt"), attrs.get("llm.token_count.prompt_details.cache_read"),
               attrs.get("llm.token_count.completion"), attrs.get("llm.token_count.total"),
               attrs.get("llm.token_count.prompt_details.cache_write"))

    def identity(key, length):
        try:
            return trace._hex_id(span.get(key), length, key)
        except trace._Bad:
            issues.add("parent" if key == "parentSpanId" else "identity")
            return trace._UNREAD if key == "parentSpanId" else None  # not a root, never matches an ID

    parent = None if span.get("parentSpanId", "") == "" else identity("parentSpanId", 16)
    return row, (identity("traceId", 32), identity("spanId", 16), parent)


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


_READ = ("input_cache_read", "input_cached_tokens", "cache_read_input_tokens")
_WRITE = ("input_cache_creation", "cache_creation_input_tokens")
_TIERS = ("input_cache_creation_5m", "input_cache_creation_1h")
_REASONING = ("output_reasoning", "output_reasoning_tokens")
_INPUT_AUDIO = ("input_audio", "input_audio_tokens")
_OUTPUT_AUDIO = ("output_audio", "output_audio_tokens")
_TOKEN_KEYS = {*_READ, *_WRITE, *_TIERS, *_REASONING, *_INPUT_AUDIO, *_OUTPUT_AUDIO,
               "input_tokens", "output_tokens", "total_tokens"}
_AMOUNTS = {"input", "output", "total"}
_BUCKETS = _TOKEN_KEYS | _AMOUNTS


def _langfuse_buckets(details, raw, issues):
    """Read disjoint parts and keep their lower bounds even when a sum is unusable."""
    remainder = 0
    if any(k in details for k in _TIERS):
        # Only tiered SDK details repurpose this key. In raw usage it is still the aggregate.
        details = details.copy()
        remainder = details.pop("cache_creation_input_tokens", 0)

    def count(field, *names):
        # Matching aliases are one count. A disagreement cannot be resolved by key order.
        values = [source[k] for source in (details, raw) for k in names if k in source]
        if not values:
            return None
        if not all(_count(n) and n == values[0] for n in values):
            issues.add(field)
            return None
        return values[0]

    cached = count("cached_tokens", *_READ)
    written = count("cache_write_tokens", *_WRITE)
    lower_write = written or 0
    if any(k in details or k in raw for k in _TIERS):
        parts = [count("cache_write_tokens", k) for k in _TIERS]
        split = sum(n for n in parts if n is not None) + (remainder if _count(remainder) else 0)
        lower_write = split if written is None else min(split, written)
        if ("cache_write_tokens" in issues or not _count(remainder) or not _count(split)
                or (written is not None and written != split)):
            issues.add("cache_write_tokens")
            written = None
        else:
            written = split

    base = count("prompt_tokens", "input", "input_tokens")
    audio = count("prompt_tokens", *_INPUT_AUDIO)
    lower_in = (base or 0) + (cached or 0) + lower_write + (audio or 0)
    prompt = None
    if base is not None and not issues.intersection(("prompt_tokens", "cached_tokens", "cache_write_tokens")):
        prompt = _number(lower_in, issues, "prompt_tokens")

    # Only normalized output is disjoint. Provider output_tokens already includes these parts.
    base_output = count("output_tokens", "output")
    reasoning = count("output_tokens", *_REASONING)
    audio = count("output_tokens", *_OUTPUT_AUDIO)
    lower_out = (base_output or 0) + (reasoning or 0) + (audio or 0)
    output = count("output_tokens", "output_tokens")
    if output is not None:
        if output < lower_out or (base_output is not None and output != lower_out):
            issues.add("output_tokens")
        else:
            lower_out = output
    elif base_output is not None:
        output = _number(lower_out, issues, "output_tokens")
    if "output_tokens" in issues:
        output = None
    total = count("total_tokens", "total", "total_tokens")
    return prompt, cached, written, output, total, lower_in, lower_out


def _langfuse_usage(obs, row, *, page):
    """Keep legacy inclusive amounts separate from normalized details and raw provider counts."""
    issues = row["issues"]
    usage, details = obs.get("usage"), obs.get("usageDetails")
    usage = {} if usage is None else usage
    details = {} if details is None else details
    if not isinstance(usage, dict):
        issues.add("usage")
        usage = {}
    if not isinstance(details, dict):
        issues.add("usage")
        details = {}
    unknown = details.keys() - _BUCKETS
    if unknown or not usage.keys() <= _BUCKETS | {"unit", "inputCost", "outputCost", "totalCost"}:
        issues.add("usage")  # never add or echo unknown names
    if not details and not usage.keys() & _BUCKETS:
        return
    unit = usage.get("unit")
    raw = {k: usage[k] for k in _TOKEN_KEYS if k in usage}
    if (row["kind"] != "LLM" or not (details or raw) or (unit is not None and unit != "TOKENS")
            or (unit is None and not page and not raw and not details.keys() & _TOKEN_KEYS)):
        issues.add("usage")
        return

    prompt, cached, written, output, total, lower_in, lower_out = _langfuse_buckets(details, raw, issues)
    # Generic zeros may be defaults. A usage-only provider breakdown can establish inclusive
    # amounts with a matching nonzero triple, never by adding cache counts to usage.input.
    legacy = {key: _number(usage.get(key), issues, "usage") or None for key in _AMOUNTS}
    legacy_total = legacy["total"]
    usage_only = bool(raw) and not details.keys() & _BUCKETS
    if usage_only and all(legacy.values()) and legacy["input"] + legacy["output"] == legacy_total:
        if prompt is None and not issues.intersection(("prompt_tokens", "cached_tokens", "cache_write_tokens")):
            prompt = legacy["input"]
        if output is None and "output_tokens" not in issues:
            output = legacy["output"]
        if total is None and "total_tokens" not in issues:
            total = legacy_total
    # Unlike cache reads and writes, these parts have no independent field on the record.
    if prompt is None and any(k in details or k in raw for k in _INPUT_AUDIO):
        issues.add("prompt_tokens")
    if output is None and any(k in details or k in raw for k in (*_REASONING, *_OUTPUT_AUDIO)):
        issues.add("output_tokens")

    confirmed = set()

    def side(key, measured, minimum, field):
        amount = legacy[key]
        if amount is not None:
            if measured == amount and amount >= minimum:
                confirmed.add(key)
            else:
                issues.add(field)
                measured = None
        elif usage_only and key in usage and measured is None:
            issues.add(field)
        amount = amount or measured
        return measured, amount, max(minimum, amount or 0)

    prompt, sent, lower_in = side("input", prompt, lower_in, "prompt_tokens")
    output, generated, lower_out = side("output", output, lower_out, "output_tokens")
    if sent is not None and (cached or 0) + (written or 0) > sent:
        # Preserve an independently plausible component if the other alone exceeds input.
        bad_read, bad_write = (cached or 0) > sent, (written or 0) > sent
        if cached is not None and (bad_read or not bad_write):
            issues.add("cached_tokens")
            cached = None
        if written is not None and (bad_write or not bad_read):
            issues.add("cache_write_tokens")
            written = None

    # Unknown parts can account for a shortfall, never for an excess. Keep the known
    # breakdown and its minimum independent of whether either side might be incomplete.
    minimum = lower_in + lower_out
    complete = prompt is not None and output is not None
    if minimum not in (total, legacy_total):
        uncertain = {k.partition("_")[0] for k in unknown if not _count(details[k]) or details[k] != 0}
        if "input" in uncertain and legacy["input"] is None:
            prompt = sent = None
        if "output" in uncertain and legacy["output"] is None and "output_tokens" not in details and "output_tokens" not in raw:
            output = generated = None

    def fits(amount):
        return amount >= minimum and (sent is None or generated is None or amount == sent + generated)

    # Only a detail total matching the known sum can corroborate the breakdown
    # against a contradictory legacy total.
    disputed = legacy_total and not fits(legacy_total) and total != minimum
    if total is not None and (not fits(total) or (legacy_total and total != legacy_total)):
        issues.add("total_tokens")
        total = None
    if disputed and complete:
        issues.add("total_tokens" if confirmed == {"input", "output"} else "usage")
        if "input" not in confirmed:
            prompt = cached = written = None
        if "output" not in confirmed:
            output = None
    elif disputed or (legacy_total and total is None and (sent is None or generated is None)):
        issues.add("total_tokens")
    _usage(row, prompt, cached, output, total, written)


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
        enclosing_id = _label(doc.get("id"))
        observations = doc["observations"]
    _need(isinstance(observations, list) and 0 < len(observations) <= trace.MAX_RECORDS,
          "expected a nonempty list of observations within the record limit")
    rows, ids, clocks, gaps = [], [], [], Counter()
    scope = None
    for obs in observations:
        _need(isinstance(obs, dict), "expected observation objects")
        issues = set()
        if page:
            _need("projectId" in obs, "missing v2 project")
            trace_id = _text(obs.get("traceId"), issues, "identity")
        else:
            trace_id = _text(obs.get("traceId", enclosing_id), issues, "identity")
            _need(trace_id is None or trace_id == enclosing_id, "observation does not belong to the trace")
        current = {}
        for key in ("projectId", "environment"):
            if key in obs or key in doc:
                current[key] = _label(obs.get(key, doc.get(key)))
                _need(doc.get(key, current[key]) == current[key], "observation scope conflicts with the trace")
        _need(scope is None or current == scope, "observation scopes differ")
        scope = current
        parent = obs.get("parentObservationId")
        if parent is not None:
            parent = _text(parent, issues, "parent") or trace._UNREAD
        ids.append((trace_id, _text(obs.get("id"), issues, "identity"), parent))
        level = obs.get("level")
        if level not in (None, "ERROR", "DEFAULT", "DEBUG", "WARNING"):
            issues.add("failed")
            level = None
        kind = _text(obs.get("type"), issues, "kind")
        if kind == "GENERATION":
            kind = "LLM"
        elif kind not in ("CHAIN", "AGENT", "TOOL", "RETRIEVER", "EMBEDDING", "GUARDRAIL", "EVALUATOR", "SPAN", "EVENT"):
            kind = "UNKNOWN"
        row = _step(kind, None if level is None else level == "ERROR", issues)
        _langfuse_usage(obs, row, page=page)
        if kind in ("LLM", "EMBEDDING") and obs.get("model") is not None:
            row["model"] = _text(obs["model"], issues, "model")
        if row["operation"] == "unknown":
            gaps["unknown_operation"] += 1
        clocks.append((_interval(obs.get("startTime"), obs.get("endTime"), row), None))
        rows.append(row)
    traces = trace._join(rows, ids, gaps, allow_multiple_roots=True, isolate_missing=True)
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
            result = _langfuse(trace._parse(text))
        except trace._Bad as exc:
            raise TraceFileError(str(exc)) from None
        except (ValueError, RecursionError):
            raise TraceFileError(expected) from None
    else:
        result = trace._load_bytes(raw, None, trace.MAX_BYTES, trace.MAX_RECORDS, False,
                                   observe_span=_observe, documents=_documents)
    rows = result["records"]
    if format == "openinference" and not any(row["kind"] is not None for row in rows):
        raise TraceFileError("expected at least one openinference.span.kind")
    names = sorted({r["tool"] for r in rows if r["tool"] is not None})
    aliases = {name: f"tool {number}" for number, name in enumerate(names, 1)}
    for row in rows:
        row["kind"] = row["kind"] or "UNKNOWN"
        row["tool"] = aliases.get(row["tool"])
        if row["timing_invalid"]:
            row["issues"].add("timing")
        row["issues"] = sorted(row["issues"])
    result["problem_steps"] = sum(bool(row["issues"]) for row in rows)
    result["source"] = format
    return result
