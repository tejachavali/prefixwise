"""Local, observation-only import of OpenInference spans from OTLP JSON bytes."""

from __future__ import annotations

import base64

from . import trace_file as trace
from .next_step import _count
from .trace_file import TraceFileError, _need

_OPERATIONS = {"LLM": "model_call", "TOOL": "execute_tool", "AGENT": "invoke_agent", "CHAIN": "chain",
               "EMBEDDING": "embeddings", "RETRIEVER": "retrieval", "RERANKER": "rerank",
               "GUARDRAIL": "guardrail", "EVALUATOR": "evaluator", "UNKNOWN": "unknown"}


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


def load_bytes(raw: bytes, *, format: str) -> dict:
    """Return observations, not judgments. Explicit model names may be sensitive. See docs/export-readers.md."""
    if type(format) is not str or format != "openinference" or not isinstance(raw, bytes):
        raise TraceFileError("expected bytes and format='openinference'")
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
        if row["timing_invalid"]:
            row["issues"].add("timing")
        row["issues"] = sorted(row["issues"])
    result["problem_steps"] = sum(bool(row["issues"]) for row in rows)
    result["source"] = format
    return result
