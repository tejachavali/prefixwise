"""Screen one OTLP export for exporter-attested exact inputs, not cache hits or savings."""

from __future__ import annotations

import re
from collections import Counter

from . import trace_file
from .classifier import MissCause

# These can separate groups, never establish a match without both attestations.
_LABELS = ("gen_ai.provider.name", "gen_ai.system", "gen_ai.request.model", "gen_ai.response.model",
           "gen_ai.request.model.version", "gen_ai.response.model.version")
_INT_SETTINGS = ("gen_ai.request.seed", "gen_ai.request.max_tokens", "gen_ai.request.choice.count",
                 "gen_ai.request.top_k")
DOUBLE_SETTINGS = ("gen_ai.request.temperature", "gen_ai.request.top_p", "gen_ai.request.frequency_penalty",
                   "gen_ai.request.presence_penalty")


def _tag(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None and value != "0" * 64


class Groups:
    """Private to one load. Only a file-local ordinal can reach a record."""

    def __init__(self):
        self._groups: dict[tuple, int] = {}

    def read_span(self, span: dict, attrs: dict) -> dict:
        exact = attrs.get("prefixwise.exact_input")
        scope = attrs.get("prefixwise.exact_scope")
        if not _tag(exact) or not _tag(scope):
            return {}
        operation = attrs.get("gen_ai.operation.name")
        if operation not in trace_file._MODEL_CALLS or span.get("status", {}).get("code") not in (1, "STATUS_CODE_OK"):
            return {}
        tenant = attrs.get("tenant.id")
        request = attrs.get("prefixwise.request_id")  # uniqueness checked across the file by trace_file
        if not all(isinstance(x, str) and x.strip() == x and x for x in (tenant, request)):
            return {}
        if (attrs.get("prefixwise.cache.cause") == MissCause.RETRY_REPLAY.value
                or "prefixwise.cache.secondary_causes" in attrs or "http.request.resend_count" in attrs):
            return {}
        if any(not isinstance(attrs[k], str) or not attrs[k].strip() for k in _LABELS if k in attrs):
            return {}
        if any(type(attrs[k]) is not int for k in _INT_SETTINGS if k in attrs):
            return {}
        if any(type(attrs[k]) not in (int, float) for k in DOUBLE_SETTINGS if k in attrs):
            return {}
        if "gen_ai.request.stream" in attrs and not isinstance(attrs["gen_ai.request.stream"], bool):
            return {}
        context = tuple(attrs.get(k) for k in (*_LABELS, *_INT_SETTINGS, *DOUBLE_SETTINGS, "gen_ai.request.stream"))
        key = tenant, operation, scope, exact, context
        return {"exact_group": self._groups.setdefault(key, len(self._groups))}


def summarize(loaded: dict, *, calls: list[dict] | None = None) -> dict:
    """Count excess membership, not chronologically later calls. Never pool files."""
    if loaded["source"] != "otlp" or any(loaded["gaps"].get(k) for k in trace_file._LINK_GAPS):
        return {}
    if calls is None:
        calls, _ = trace_file._model_calls(loaded)
    sizes = Counter(r["exact_group"] for r in calls if "exact_group" in r and not trace_file._left_out(r))
    if not sizes:
        return {}
    marked = sum(sizes.values())
    return {"marked_calls": marked, "repeated_groups": sum(n > 1 for n in sizes.values()),
            "additional_calls": marked - len(sizes)}


def render(summary: dict, verbose: bool) -> list[str]:
    if not summary:
        return []
    marked = trace_file._n(summary["marked_calls"], "marked call")
    groups = trace_file._n(summary["repeated_groups"], "repeated group")
    extra = trace_file._n(summary["additional_calls"], "call")
    lines = [f"Exact inputs: {marked}, {groups}, {extra} beyond one per group (not savings)."]
    if verbose:
        lines.append("  Matches rely on reported full inputs and scope, not on shared prefixes or retry flags.")
    return lines
