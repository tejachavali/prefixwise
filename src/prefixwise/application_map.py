"""A span-level map of one in-memory OTLP export. No discovery, file access or model calls."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Literal, TypedDict

from . import otel, trace_file


class MapNode(TypedDict):
    alias: str
    parent: str | None
    operation: str | None
    provider: str | None
    model: str | None
    tool: str | None
    max_tokens: int | None
    stream: bool | None
    duration_ns: int | None


class ApplicationMap(TypedDict):
    version: Literal["v1"]
    nodes: list[MapNode]
    layers: dict[str, list[str] | None]
    gaps: dict[str, int]


_INFRA = ("gateway", "engine", "accelerator")
_PROVIDERS = frozenset(otel._LITELLM_PROVIDERS.values())
_MODEL = {op for op, layer in trace_file._OPERATIONS.items() if layer == "provider"}
_LIMIT = "gen_ai.request.max_tokens"


def _spans(raw: bytes) -> Iterator[dict]:
    # load_bytes omits names and settings. Revisit the same immutable, bounded bytes in
    # record order with its parser, rather than putting raw labels in general trace records.
    for _, doc in trace_file._documents(raw.decode("utf-8-sig"), "expected OTLP JSON"):
        for span, _ in trace_file._spans(doc):
            yield span


def _provider(attrs: dict) -> str | None:
    name = attrs.get("gen_ai.provider.name", attrs.get("gen_ai.system"))
    if name in _PROVIDERS and attrs.get("gen_ai.system", name) == name:
        return name
    return None


def _limit(span: dict, attrs: dict) -> int | None:
    value = attrs.get(_LIMIT)
    if type(value) is not int or not 0 < value < 2**31:
        return None
    # The shared reader accepts leading zeros on some integers. Require canonical
    # OTLP decimal strings here, or the equivalent JSON integer.
    encoded = next(a["value"]["intValue"] for a in span["attributes"] if a["key"] == _LIMIT)
    return value if encoded in (value, str(value)) else None


def application_map(raw: bytes) -> ApplicationMap:
    """Map one operator-scoped OTLP JSON or JSON Lines export to JSON-ready v1 data.

    Example: ``application_map(export_bytes)["layers"]["engine"]`` returns the span
    aliases explicitly marked as engine spans, or None if unknown. A parent is a
    direct link, never a guess from labels. Aliases are local to this result.
    Raises trace_file.TraceFileError for invalid, mixed-scope or non-OTLP input.
    """
    if type(raw) is not bytes:
        raise trace_file.TraceFileError("expected OTLP JSON bytes")
    loaded = trace_file.load_bytes(raw)
    if loaded["source"] != "otlp":
        raise trace_file.TraceFileError("expected OTLP JSON, not ledger rows")

    nodes: list[MapNode] = []
    layers: dict[str, list[str]] = {k: [] for k in ("model", "tool", "retrieval", "provider", *_INFRA)}
    models: dict[str, str] = {}
    for record, span in zip(loaded["records"], _spans(raw), strict=True):
        attrs = trace_file._attributes(span, "span")
        alias = f"span {len(nodes) + 1}"
        parent = record["parent"]
        operation = record["operation"] if record["operation"] in trace_file._OPERATIONS else None
        provider = _provider(attrs)
        model = None
        if operation in _MODEL:
            layers["model"].append(alias)
            name = attrs.get("gen_ai.request.model")
            if isinstance(name, str) and name.strip():
                model = models.setdefault(name, f"model {len(models) + 1}")
        elif operation == "execute_tool":
            layers["tool"].append(alias)
        elif operation == "retrieval":
            layers["retrieval"].append(alias)
        if provider is not None:
            layers["provider"].append(alias)
        layer = attrs.get("prefixwise.layer")
        if layer in _INFRA:
            layers[layer].append(alias)

        generation = operation in trace_file._MODEL_CALLS
        stream = attrs.get("gen_ai.request.stream")
        nodes.append({"alias": alias, "parent": f"span {parent + 1}" if parent is not None else None,
                      "operation": operation, "provider": provider, "model": model, "tool": record.get("tool"),
                      "max_tokens": _limit(span, attrs) if generation else None,
                      "stream": stream if generation and type(stream) is bool else None,
                      "duration_ns": record["duration_ns"]})
    return {"version": "v1", "nodes": nodes, "layers": {k: v or None for k, v in layers.items()},
            "gaps": dict(loaded["gaps"])}
