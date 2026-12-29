"""A separate nvidia-smi snapshot. Never join a GPU sample to an operation."""

from __future__ import annotations

import io
import os
import re
from datetime import datetime, timedelta
from statistics import median

from .trace_file import MAX_BYTES, MAX_RECORDS, TraceFileError, _n, _read_regular

_HEADER = ["timestamp", "index", "utilization.gpu [%]", "memory.used [MiB]", "memory.total [MiB]"]
_MS = timedelta(milliseconds=1)


def _read(path: str | os.PathLike) -> str:
    try:
        raw = _read_regular(path)
        text = raw.decode("utf-8-sig")
    except (AttributeError, OSError, ValueError):
        raise TraceFileError("expected a finished regular UTF-8 GPU CSV file without links") from None
    if len(raw) > MAX_BYTES:
        raise TraceFileError(f"GPU CSV exceeds {MAX_BYTES:,} bytes; select a shorter window")
    return text


def _metric(field: str, unit: str, maximum: int) -> int | None:
    if field in ("[N/A]", "N/A", "[Not Supported]"):
        return None
    value, _, suffix = field.partition(" ")
    if suffix != unit or not re.fullmatch("[0-9]{1,14}", value) or int(value) > maximum:
        raise ValueError
    return int(value)


def _sample(fields: list[str]):
    stamp, index, gpu, used, total = fields
    if not re.fullmatch(r"\d{4}/\d\d/\d\d \d\d:\d\d:\d\d\.\d{3}", stamp, re.ASCII):
        raise ValueError
    when = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f")
    if not re.fullmatch("[0-9]{1,10}", index) or int(index) >= 2**32:
        raise ValueError
    # NVML reports memory in unsigned 64-bit bytes.
    memory = _metric(used, "MiB", 2**44 - 1)
    capacity = _metric(total, "MiB", 2**44 - 1)
    if capacity == 0 or (capacity is not None and memory is not None and memory > capacity):
        raise ValueError
    return int(index), when, (_metric(gpu, "%", 100), memory, capacity)


def _stats(values: list[int]) -> dict:
    return {"samples": len(values), "median": median(values) if values else None, "peak": max(values, default=None)}


def _device(series, first: datetime) -> dict:
    times = sorted(series)
    gpu = [g for g, _, _ in series.values() if g is not None]
    used = [u for _, u, _ in series.values() if u is not None]
    total = next((t for _, _, t in series.values() if t is not None), None)
    margins = [t - u for _, u, t in series.values() if t is not None and u is not None]
    return {
        "samples": len(times), "start_offset_ms": (times[0] - first) // _MS,
        "span_ms": (times[-1] - times[0]) // _MS,
        "max_gap_ms": max(((b - a) // _MS for a, b in zip(times, times[1:])), default=None),
        "utilization_pct": {**_stats(gpu), "at_100": gpu.count(100) if gpu else None},
        "memory_used_mib": _stats(used), "memory_total_mib": total,
        "paired_samples": len(margins), "min_headroom_mib": min(margins, default=None),
        "at_capacity": margins.count(0) if margins else None,
    }


def summarize(path: str | os.PathLike) -> dict:
    """Summarize one fixed-layout capture. Ambiguous input invalidates the entire series."""
    # None of these native columns contains commas, quoting or embedded line breaks.
    lines = io.StringIO(_read(path))
    if [s.strip() for s in next(lines, "").split(",", 5)] != _HEADER:
        raise TraceFileError("expected nvidia-smi CSV header: " + ", ".join(_HEADER))
    series = {}
    totals = {}
    rows = invalid = duplicates = 0
    partial = False
    for line in lines:
        if not line.strip():
            continue
        rows += 1
        if rows > MAX_RECORDS:
            raise TraceFileError(f"GPU CSV exceeds {MAX_RECORDS:,} samples; select a shorter window")
        try:
            index, stamp, sample = _sample([s.strip() for s in line.split(",", 5)])
        except ValueError:
            invalid += 1
            continue
        device = series.setdefault(index, {})
        total = sample[2]
        if total is not None and totals.setdefault(index, total) != total:
            invalid += 1
        elif stamp in device:
            if device[stamp] == sample:
                duplicates += 1
            else:
                invalid += 1
        else:
            device[stamp] = sample
            partial |= None in sample
    # A missing total cannot supply headroom, but a known fixed capacity still
    # rules out larger readings on this index, regardless of file order.
    for index, capacity in totals.items():
        invalid += sum(u is not None and u > capacity and t is None for _, u, t in series[index].values())
    devices = []
    status = "ambiguous" if invalid else "unavailable"
    if series and not invalid:
        first = min(min(samples) for samples in series.values())
        devices = [_device(samples, first) for samples in series.values()]
        if any(d["utilization_pct"]["samples"] or d["memory_used_mib"]["samples"] for d in devices):
            status = "partial" if partial else "observed"
    return {"status": status, "rows": rows, "invalid_rows": invalid, "duplicate_rows": duplicates, "devices": devices}


def render(summary: dict, verbose: bool) -> list[str]:
    lines = [f"GPU context ({summary['status']}): {_n(summary['rows'], 'row')}, "
             f"{_n(summary['duplicate_rows'], 'duplicate')}. Device samples only, not attributed to these requests."]
    if summary["invalid_rows"]:
        lines.append(f"  {_n(summary['invalid_rows'], 'invalid or conflicting row')}; all GPU measurements withheld.")
    for i, device in enumerate(summary["devices"], 1):
        lines.append(f"  Series {i}: {_n(device['samples'], 'sample')} spanning {device['span_ms']} ms.")
        if verbose:
            lines.append(f"    Start offset {device['start_offset_ms']} ms; largest gap "
                         + (f"{device['max_gap_ms']} ms." if device["max_gap_ms"] is not None else "unknown."))
        gpu = device["utilization_pct"]
        memory = device["memory_used_mib"]
        if gpu["samples"]:
            lines.append(f"    Utilization: median {gpu['median']}%, peak {gpu['peak']}%, "
                         f"{gpu['at_100']}/{gpu['samples']} at 100%.")
        if memory["samples"]:
            lines.append(f"    Memory used: median {memory['median']} MiB, peak {memory['peak']} MiB "
                         f"({_n(memory['samples'], 'sample')}).")
        if device["paired_samples"]:
            lines.append(f"    Total {device['memory_total_mib']} MiB; minimum headroom {device['min_headroom_mib']} "
                         f"MiB; used equaled total in {device['at_capacity']}/{_n(device['paired_samples'], 'pair')}.")
    return lines
