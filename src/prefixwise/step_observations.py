"""Failures and explicit latency-limit crossings in a single recorded OTLP trace."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Literal, TypedDict

from . import agent_findings, execution, trace_file


class Observation(TypedDict):
    step: int
    parent_step: int | None
    operation: str
    kind: Literal["failure", "latency_over_limit"]
    start_ns: int | None
    duration_ns: int | None


class Unknown(TypedDict):
    step: int | None
    reason: str


class Report(TypedDict):
    root_step: int | None
    root_ns: int | None
    latency_limits_ns: dict[str, int]
    latency: dict
    observations: list[Observation]
    unknowns: list[Unknown]
    occupied_ns: int | None
    shared_ns: int | None


def _coverage(intervals: list[tuple[int, int]]) -> tuple[int, int]:
    """Time covered by at least one, and by at least two, observed intervals."""
    intervals.sort()
    right = 0
    overlaps = []
    for start, duration in intervals:
        # Any earlier interval reaching past this start covers it up to its end.
        # Union the intersections too: a three-way overlap is still one interval.
        if start < right:
            overlaps.append((start, min(duration, right - start)))
        right = max(right, start + duration)
    return execution._union_ns(intervals), execution._union_ns(overlaps)


def report(loaded: dict, *, latency_limits_ns: Mapping[str, int]) -> Report:
    """Return JSON-ready observations in file order, not diagnoses or unique calls.

    Example: report(trace_file.load("run.json"), latency_limits_ns={"chat": 2_000_000_000}).
    Supply nonnegative integer limits per operation; {} checks only failures.
    Steps index loaded['records'] from zero. Check unknowns before interpreting
    empty results. Occupied and shared times cover only the observed signals.
    """
    if not isinstance(latency_limits_ns, Mapping):
        raise ValueError("expected latency limits by operation")
    limits = dict(latency_limits_ns)
    for operation, limit in limits.items():
        if operation not in execution._OPERATIONS or type(limit) is not int or not 0 <= limit < 2**64:
            raise ValueError("expected known operations and nonnegative uint64 latency limits in ns")

    result: Report = {"root_step": None, "root_ns": None, "latency_limits_ns": limits,
                      "latency": execution.analyze(loaded)["latency"], "observations": [],
                      "unknowns": [], "occupied_ns": None, "shared_ns": None}
    unknowns = result["unknowns"]
    # The loader's identity gaps are file-wide. Never reconstruct membership by
    # matching times, labels or operations, even if two spans look identical.
    if loaded["source"] != "otlp":
        unknowns.append({"step": None, "reason": "flat_ledger"})
    else:
        for gap in trace_file._LINK_GAPS:
            if loaded["gaps"].get(gap):
                unknowns.append({"step": None, "reason": gap})
        if loaded["traces"] > 1:
            unknowns.append({"step": None, "reason": "multiple_traces"})
    if unknowns:
        return result

    records = loaded["records"]
    links = defaultdict(list)
    for step, row in enumerate(records):
        if row["parent"] is None:
            result["root_step"] = step
        else:
            links[row["parent"]].append(step)
    root_ns, starts = agent_findings._clock(records, links)
    result["root_ns"] = root_ns
    intervals = []
    for step, row in enumerate(records):
        duration, operation = row["duration_ns"], row["operation"]
        if row["dropped"]:
            unknowns.append({"step": step, "reason": "dropped_attributes"})
        if operation == "unknown":
            unknowns.append({"step": step, "reason": "unknown_operation"})
        if duration is None:
            reason = "invalid_timing" if row["timing_invalid"] else "missing_timing"
            unknowns.append({"step": step, "reason": reason})
        elif not duration or (row["parent"] is not None and row["siblings_start_ns"] is None):
            unknowns.append({"step": step, "reason": "unplaced_interval"})

        # A failed record is not a successful latency sample, even with a clock.
        if not row["failed"] and (row["dropped"] or duration is None or operation not in limits
                                  or duration <= limits[operation]):
            continue
        result["observations"].append({"step": step, "parent_step": row["parent"], "operation": operation,
                                       "kind": "failure" if row["failed"] else "latency_over_limit",
                                       "start_ns": starts.get(step), "duration_ns": duration})
        if root_ns is not None:
            intervals.append((starts[step], duration))
    if root_ns is not None:
        result["occupied_ns"], result["shared_ns"] = _coverage(intervals)
    return result
