"""Local, observation-only import of OpenInference spans from OTLP JSON bytes."""

from __future__ import annotations

import base64

from . import trace_file as trace
from .next_step import _count
from .trace_file import TraceFileError, _need

_OPERATIONS = {"LLM": "model_call", "TOOL": "execute_tool", "AGENT": "invoke_agent", "CHAIN": "chain",
               "EMBEDDING": "embeddings", "RETRIEVER": "retrieval", "RERANKER": "rerank",
               "GUARDRAIL": "guardrail", "EVALUATOR": "evaluator", "UNKNOWN": "unknown"}


def _label(value):
    _need(isinstance(value, str) and value.strip(), "expected a nonblank OpenInference label")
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
    row = {k: native[k] for k in ("parent", "dropped", "duration_ns", "timing_invalid", "siblings_start_ns",
                                  "prompt_tokens", "cached_tokens")}
    failed = native["failed"] if ok or native["failed"] else None
    row.update(kind=kind, operation=_OPERATIONS.get(kind, "unknown"), failed=failed, model=None, tool=None,
               output_tokens=None, total_tokens=None, cache_write_tokens=None)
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
    result["source"] = format
    return result
