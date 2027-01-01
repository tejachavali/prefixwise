"""One local request timeline. Join only by explicit id, never by time or file order.

GPU samples describe the shared device during the request window, not an engine operation.
See docs/request_timeline.md for the operator attestations and input formats.
"""

from __future__ import annotations

import io
import re
from datetime import datetime, timedelta
from typing import Literal, TypedDict

from . import accelerator, trace_file as trace

_ID = "prefixwise.request_id"
_TENANT = "tenant.id"
_OTHER_SCOPES = set(trace._ORG_KEYS) - {_TENANT}
_PHASES = ("queued", "scheduled", "first_token", "finished")
_FIELDS = {_ID, _TENANT, "clock", *(phase + "_ns" for phase in _PHASES)}
_EPOCH = datetime(1970, 1, 1)


class GPUContext(TypedDict):
    relation: Literal["time_matched_shared_context"]
    devices: list[dict]


class Timeline(TypedDict):
    version: Literal[1]
    request_duration_ns: int | None
    engine_offsets_ns: dict[str, int] | None
    gpu_context: GPUContext | None
    unknowns: dict[str, str]


def _label(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}", value) is not None


def _metadata(holder: dict) -> dict:
    if not isinstance(holder, dict):
        raise ValueError
    dropped = holder.get("droppedAttributesCount", 0)
    attrs = trace._attributes(holder, "metadata")
    if type(dropped) is not int or dropped or attrs.keys() & _OTHER_SCOPES:
        raise ValueError
    return attrs


def _request_span(span: dict, attrs: dict) -> bool:
    kind = span.get("kind")
    if type(kind) not in (int, str):
        return False
    if kind in (3, "SPAN_KIND_CLIENT"):
        return attrs.get("gen_ai.operation.name") in trace._MODEL_CALLS
    return (kind in (1, "SPAN_KIND_INTERNAL") and span.get("name") == "prefixwise.cache"
            and _label(attrs.get("prefixwise.provider")))


def _window(raw: bytes, tenant: str, request: str) -> tuple[int, int] | None:
    if not _label(tenant) or not _label(request):
        raise ValueError
    # Apply inspect's limits, organization checks, identity and graph validation. A missing
    # parent is fine: we never traverse parents. The normal report deliberately omits ids and
    # timestamps; read those from the same immutable bytes, never add them to inspect.
    loaded = trace.load_bytes(raw)
    if loaded["source"] != "otlp" or any(loaded["gaps"][gap] for gap in trace._UNJOINED):
        raise ValueError
    window = None
    for _, doc in trace._documents(raw.decode("utf-8-sig"), "expected OTLP"):
        for batch in doc["resourceSpans"]:
            resource = _metadata(batch.get("resource", {}))
            if _ID in resource or resource.get(_TENANT, tenant) != tenant:
                raise ValueError
            for group in batch.get("scopeSpans", []):
                scope = group.get("scope", {})
                if _metadata(scope).keys() & {_ID, _TENANT}:
                    raise ValueError
                for span in group.get("spans", []):
                    attrs = _metadata(span)
                    if attrs.get(_TENANT, resource.get(_TENANT)) != tenant:
                        raise ValueError
                    if scope.get("name") != "prefixwise":
                        if _ID in attrs:
                            raise ValueError
                        continue
                    if not _label(attrs.get(_ID)):
                        raise ValueError
                    if attrs[_ID] != request:
                        continue
                    if not _request_span(span, attrs):
                        raise ValueError
                    start = trace._epoch_ns(span.get("startTimeUnixNano"))
                    end = trace._epoch_ns(span.get("endTimeUnixNano"))
                    if start is None or end is None or start >= end:
                        raise ValueError
                    window = start, end
    return window


def _engine(raw: bytes, tenant: str, request: str, start: int, end: int) -> dict[str, int] | None:
    if not isinstance(raw, bytes):
        raise ValueError
    text = trace._decode(raw, None, trace.MAX_BYTES, "expected engine records")
    seen = set()
    match = None
    for _, row in trace._documents(text, "expected engine records"):
        if not isinstance(row, dict) or row.keys() != _FIELDS or len(seen) >= trace.MAX_RECORDS:
            raise ValueError
        key = row[_ID]
        if row[_TENANT] != tenant or row["clock"] != "shared_unix_ns" or not _label(key) or key in seen:
            raise ValueError
        seen.add(key)
        times = [trace._epoch_ns(row[phase + "_ns"]) for phase in _PHASES]
        if None in times or times != sorted(times):
            raise ValueError
        if key == request:
            if times[0] < start or times[-1] > end:
                raise ValueError
            match = {phase: stamp - start for phase, stamp in zip(_PHASES, times)}
    return match


def _unix_ns(stamp: datetime) -> int:
    # Native CSV timestamps are naive to the millisecond. Only called for attested UTC.
    return ((stamp - _EPOCH) // timedelta(milliseconds=1)) * 1_000_000


def _devices(raw: bytes, start: int, end: int) -> list[dict]:
    if not isinstance(raw, bytes):
        raise ValueError
    lines = io.StringIO(trace._decode(raw, None, trace.MAX_BYTES, "expected GPU CSV"))
    if [s.strip() for s in next(lines, "").split(",", 5)] != accelerator._HEADER:
        raise ValueError
    series, capacities = {}, {}
    for n, line in enumerate((line for line in lines if line.strip()), 1):
        if n > trace.MAX_RECORDS:
            raise ValueError
        index, stamp, sample = accelerator._sample([s.strip() for s in line.split(",", 5)])
        total = sample[2]
        if total is not None and capacities.setdefault(index, total) != total:
            raise ValueError
        if series.setdefault(index, {}).setdefault(stamp, sample) != sample:
            raise ValueError

    # Validate even outside the window. Do not interpolate between samples straddling it.
    devices = []
    for index, samples in sorted(series.items()):
        if index in capacities and any(u is not None and u > capacities[index] for _, u, _ in samples.values()):
            raise ValueError
        inside = {t: sample for t, sample in samples.items() if start <= _unix_ns(t) < end}
        if not any(g is not None or u is not None for g, u, _ in inside.values()):
            continue
        first = min(inside)
        device = accelerator._device(inside, first)
        del device["start_offset_ms"]
        device.update(first_offset_ns=_unix_ns(first) - start, last_offset_ns=_unix_ns(max(inside)) - start)
        devices.append(device)
    return devices


def request_timeline(spans: bytes, engine: bytes, *, tenant_id: str, request_id: str,
                     gpu_csv: bytes | None = None, gpu_tenant_id: str | None = None,
                     gpu_clock: str | None = None) -> Timeline:
    """Read OTLP JSON and operator engine JSON Lines. All times are relative to the request start.

    Only pass gpu_clock="shared_utc" for a synchronized UTC capture from gpu_tenant_id.
    Missing or ambiguous evidence yields null observations and fixed reasons in unknowns.
    """
    unknowns: dict[str, str] = {}
    result: Timeline = {"version": 1, "request_duration_ns": None, "engine_offsets_ns": None,
                        "gpu_context": None, "unknowns": unknowns}
    try:
        window = _window(spans, tenant_id, request_id)
    except ValueError:
        unknowns["request"] = "invalid_or_ambiguous_export"
        return result
    if window is None:
        unknowns["request"] = "request_not_found"
        return result
    start, end = window
    result["request_duration_ns"] = end - start
    try:
        result["engine_offsets_ns"] = _engine(engine, tenant_id, request_id, start, end)
        if result["engine_offsets_ns"] is None:
            unknowns["engine"] = "request_not_found"
    except ValueError:
        unknowns["engine"] = "invalid_or_ambiguous_records"

    if gpu_csv is None:
        unknowns["gpu"] = "not_supplied"
    elif gpu_tenant_id != tenant_id or gpu_clock != "shared_utc":
        unknowns["gpu"] = "unverified_scope_or_clock"
    else:
        try:
            devices = _devices(gpu_csv, start, end)
            if devices:
                result["gpu_context"] = {"relation": "time_matched_shared_context", "devices": devices}
            else:
                unknowns["gpu"] = "no_observations_in_window"
        except ValueError:
            unknowns["gpu"] = "invalid_or_ambiguous_capture"
    return result
