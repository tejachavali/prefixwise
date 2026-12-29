"""Observed records, sibling intervals and latency, independent of cache verdicts.

Inputs to analyze are the sanitized records from trace_file.load or load_bytes. Only
relative times within the same direct parent are comparable here. Even overlapping
spans need not represent simultaneous work on a server.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from heapq import heappop, heappush

from . import generation, repeated, trace_file
from .classifier import MissCause

_MODEL = {op for op, layer in trace_file._OPERATIONS.items() if layer == "provider"}
_OPERATIONS = set(trace_file._OPERATIONS) | {"request", "cache"}


def reply_exposure(parent_ns: int, intervals: Sequence[tuple[int, int, int]]) -> tuple[int, int] | None:
    """Return (interval overlap, total reply time) in request-ns, or None if inconsistent.

    Supply a complete group ready together at parent start, in service order. Each
    (start offset, duration, reply offset) is in ns. Each reply must precede or
    coincide with the next start. Under this contract the current and all later
    requests are awaiting replies throughout each interval. This is neither wall
    time nor a prediction of time saved. The caller checks membership and status.
    """
    if type(parent_ns) is not int or parent_ns <= 0 or not intervals:
        return None
    previous = overlap = replies = 0
    for i, (start, duration, reply) in enumerate(intervals):
        if not all(type(n) is int for n in (start, duration, reply)):
            return None
        if not previous <= start < start + duration <= reply <= parent_ns:
            return None
        overlap += (len(intervals) - i) * duration
        replies += reply
        previous = reply
    return overlap, replies


def _distribution(values: list[int]) -> dict:
    """Nearest ranks without rounding or converting nanoseconds to floats."""
    values.sort()
    n = len(values)
    return {"samples": n, **{f"p{p}": values[(p * n - 1) // 100] if n else None for p in (50, 95, 99)}}


def _latency(records: list[dict]) -> dict:
    durations = []
    failed = invalid = missing = 0
    for row in records:
        duration = row.get("duration_ns")
        if row["failed"]:
            failed += 1
        elif row.get("timing_invalid") or (duration is not None and (type(duration) is not int or duration < 0)):
            invalid += 1
        elif duration is None:
            missing += 1
        else:
            durations.append(duration)
    return {**_distribution(durations), "failed": failed, "invalid": invalid, "missing": missing}


@dataclass(frozen=True)
class _Group:
    shape: str
    simultaneous: bool
    peak: int
    union: int
    width: int
    exposure: tuple[int, int] | None


def _measure(parent: dict, children: list[dict], operation: str) -> _Group | None:
    # Never drop just one failed, incomplete or instantaneous interval: doing so
    # could turn overlapping siblings into an apparently serial group.
    for row in (parent, *children):
        duration = row.get("duration_ns")
        if (row["failed"] or row["dropped"] or row.get("timing_invalid") or
                type(duration) is not int or duration <= 0):
            return None
    limit = parent["duration_ns"]
    intervals = []
    for row in children:
        start, duration = row.get("siblings_start_ns"), row["duration_ns"]
        if type(start) is not int or start < 0 or start + duration > limit:
            return None
        intervals.append((start, duration, row.get("reply_ns")))
    intervals.sort(key=lambda item: item[0])

    # Half-open intervals: a finish at the next start does not overlap it.
    ends = []
    peak = union = right = components = 0
    simultaneous = False
    last = None
    for start, duration, _ in intervals:
        while ends and ends[0] <= start:
            heappop(ends)
        if not ends:
            components += 1
        end = start + duration
        heappush(ends, end)
        peak = max(peak, len(ends))
        simultaneous |= start == last
        last = start
        union += max(0, end - max(right, start))
        right = max(right, end)
    shape = "serial" if peak == 1 else "overlap" if components == 1 else "mixed"
    exposure = reply_exposure(limit, intervals) if operation in _OPERATIONS and shape == "serial" else None
    return _Group(shape, simultaneous, peak, union, len(children), exposure)


def _summary(groups: list[_Group | None]) -> dict:
    known = [g for g in groups if g is not None]
    shapes = Counter(g.shape for g in known)
    exposed = [g for g in known if g.exposure is not None]
    return {
        "sibling_groups": len(groups), "comparable_groups": len(known), "unknown_groups": len(groups) - len(known),
        "serial_groups": shapes["serial"], "overlap_groups": shapes["overlap"], "mixed_groups": shapes["mixed"],
        "simultaneous_start_groups": sum(g.simultaneous for g in known),
        "peak_siblings": max((g.peak for g in known), default=None),
        "union_ns": _distribution([g.union for g in known]) if known else None,
        "reply_exposure": {"groups": len(exposed), "requests": sum(g.width for g in exposed),
                           "overlap_ns": sum(g.exposure[0] for g in exposed),
                           "reply_ns": sum(g.exposure[1] for g in exposed)} if exposed else None,
    }


def _execution(loaded: dict, operations: list[str]) -> dict:
    records = loaded["records"]
    links = defaultdict(list)
    for i, row in enumerate(records):
        if row["parent"] is not None:
            links[row["parent"]].append(i)
    widths = Counter(map(len, links.values()))
    # Gaps are file-level counts. Do not guess which group a missing link affects.
    reliable = loaded["source"] == "otlp" and not any(loaded["gaps"].get(key) for key in trace_file._LINK_GAPS)
    groups = defaultdict(list)
    for parent, indices in links.items():
        if len(indices) < 2:
            continue
        kinds = {operations[i] for i in indices}
        kind = kinds.pop() if len(kinds) == 1 else "mixed"
        group = _measure(records[parent], [records[i] for i in indices], kind) if reliable else None
        groups[kind].append(group)
    return {
        "linked_children": sum(map(len, links.values())), "parents": len(links),
        "widths": [{"width": w, "parents": widths[w]} for w in sorted(widths)],
        **_summary([g for cohort in groups.values() for g in cohort]),
        "by_operation": {op: _summary(groups[op]) for op in sorted(groups)},
    }


def _findings(execution: dict, observations: dict) -> list[dict]:
    findings = []
    for op, cohort in execution["by_operation"].items():
        n, serial = cohort["comparable_groups"], cohort["serial_groups"]
        if not n or op in ("unknown", "cache"):
            continue
        label = {"embeddings": "embedding calls", "chat": "chat calls", "execute_tool": "tool calls",
                 "invoke_agent": "agent calls", "generate_content": "content generation calls",
                 "text_completion": "text completion calls", "retrieval": "retrieval calls",
                 "request": "request spans", "mixed": "calls of different kinds"}.get(op, "child spans")
        if n == 1:
            shape = "no overlap" if serial else "partial overlap" if cohort["mixed_groups"] else "overlap"
            what = f"In the only comparable group, {label} showed {shape}."
        elif serial == n:
            what = f"In {serial:,} of {n:,} comparable groups, {label} showed no overlap."
        else:
            what = (f"Of {n:,} comparable groups of {label}, {serial:,} showed no overlap, "
                    f"{cohort['overlap_groups']:,} showed overlap and {cohort['mixed_groups']:,} were mixed.")
        if serial and op == "embeddings":
            step = ("If non-overlap repeats with independent calls, test batching and compare correctness "
                    "and end-to-end latency.")
        elif serial:
            step = "Check whether later calls needed earlier results before changing call order."
        else:
            step = "Compare the last child finish with the parent finish; adding child durations counts overlap twice."
        findings.append({"what": what, "next": step})
    findings.extend(generation.findings(observations.get("generation", {})))
    if extra := observations.get("repeated", {}).get("additional_calls"):
        findings.append({"what": f"Matching full inputs: {trace_file._n(extra, 'call')} beyond one per group.",
                         "next": "Check determinism, freshness, authorization and side effects before considering reuse."})
    return findings


def analyze(loaded: dict) -> dict:
    """Describe all operation records, not distinct requests or cache-judged calls.

    A sibling group is all observed direct children of one parent with at least
    two children. A chain connected by overlaps counts as overlap; a group with
    both overlap and separate components counts as mixed. Widths include parents
    with a single child. Union percentiles use one observation per comparable
    group, never a sum across parents. Latency uses nonfailed records by operation.
    """
    ledger = loaded["source"] == "ledger"
    operations = []
    buckets = defaultdict(list)
    for row in loaded["records"]:
        name = row.get("api") if ledger else row["operation"]
        op = name if name in _OPERATIONS else "unknown"
        operations.append(op)
        buckets[op].append(row)
    counts = {op: len(buckets[op]) for op in sorted(buckets)}
    timings = {op: _latency(buckets[op]) for op in counts}
    totals = {key: sum(t[key] for t in timings.values()) for key in ("samples", "failed", "invalid", "missing")}
    execution = _execution(loaded, operations)
    observations = _observations(loaded)
    return {
        "workload": {"records": len(operations), "failed": totals["failed"], "operations": counts,
                     "model_calls": len(operations) if ledger else sum(counts.get(op, 0) for op in _MODEL)},
        "execution": execution,
        "latency": {"unit": "ns", **totals, "operations": timings},
        "observations": observations,
        "findings": _findings(execution, observations),
    }


def _observations(loaded: dict) -> dict:
    """Only explicit measurements. Unreliable links could count the same work more than once."""
    if any(loaded["gaps"].get(key) for key in trace_file._LINK_GAPS):
        return {}
    records = loaded["records"]
    out = {}
    calls, _ = trace_file._model_calls(loaded)
    if phases := generation.summarize(loaded, calls=calls):
        out["generation"] = phases
    if matches := repeated.summarize(loaded, calls=calls):
        out["repeated"] = matches
    embeddings = [r for r in records if r["operation"] == "embeddings"]
    grades = [r["correct"] for r in embeddings if not r["dropped"] and r["correct"] is not None]
    if grades:
        out["embedding_grades"] = {"true": sum(grades), "graded": len(grades), "records": len(embeddings)}
    roots = [r for r in records if "process_cpu_ns" in r]
    samples = [r["process_cpu_ns"] for r in roots if not r["failed"] and not r["dropped"]
               and r["process_cpu_ns"] is not None]
    if samples:
        out["process_cpu_ns"] = {"server_roots": len(roots), **_distribution(samples)}

    eligible = [r for r in calls if not trace_file._left_out(r)]
    priced = sum(r["priced"] for r in eligible)
    if priced:
        out["pricing"] = {"priced": priced, "eligible": len(eligible)}
    judged = [r for r in eligible if r["cause"] is not None]
    retries = sum(r["cause"] == MissCause.RETRY_REPLAY.value or r["secondary_retry"] for r in judged)
    if retries:
        out["retry_replay"] = {"flagged": retries, "judged": len(judged)}
    return out
