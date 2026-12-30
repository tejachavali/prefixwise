"""Local, observation-only import of OpenInference spans from OTLP JSON bytes."""

from __future__ import annotations

from . import trace_file as trace
from .next_step import _count
from .trace_file import TraceFileError, _need

_OPERATIONS = {"LLM": "model_call", "TOOL": "execute_tool", "AGENT": "invoke_agent", "CHAIN": "chain",
               "EMBEDDING": "embeddings", "RETRIEVER": "retrieval", "RERANKER": "rerank",
               "GUARDRAIL": "guardrail", "EVALUATOR": "evaluator", "UNKNOWN": "unknown"}


def _label(value):
    _need(isinstance(value, str) and value.strip(), "expected a nonblank OpenInference label")
    return value


def _observe(span, attrs, gaps):
    kind = _label(attrs.get("openinference.span.kind"))
    kind = kind if kind in _OPERATIONS else "UNKNOWN"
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
    row.update(kind=kind, operation=_OPERATIONS[kind], failed=True if native["failed"] else False if ok else None,
               model=None, tool=None, output_tokens=None, total_tokens=None, cache_write_tokens=None)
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
        _need(prompt is None or cache <= prompt, "cache counts exceed input")
        if total is not None:
            minimum = (prompt if prompt is not None else cache) + (output or 0)
            _need(minimum <= total and (prompt is None or output is None or minimum == total),
                  "inconsistent OpenInference total")
    return row


def load_bytes(raw: bytes, *, format: str) -> dict:
    """Return observations, not judgments. Explicit model names may be sensitive. See docs/export-readers.md."""
    if type(format) is not str or format != "openinference" or not isinstance(raw, bytes):
        raise TraceFileError("expected bytes and format='openinference'")
    result = trace._load_bytes(raw, None, trace.MAX_BYTES, trace.MAX_RECORDS, False, observe_span=_observe)
    rows = result["records"]
    names = sorted({r["tool"] for r in rows if r["tool"] is not None})
    aliases = {name: f"tool {number}" for number, name in enumerate(names, 1)}
    for row in rows:
        row["tool"] = aliases.get(row["tool"])
    result["source"] = format
    return result
