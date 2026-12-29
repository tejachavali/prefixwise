"""Optional generation measurements. Never derive a phase by subtracting from wall time."""

from __future__ import annotations

from collections import Counter

from .next_step import _count

_CHUNK = "gen_ai.response.time_to_first_chunk"
_LABELS = {"queue_wait": "Initial queue wait", "first_token": "Time to first token",
           "first_chunk": "Time to first chunk", "decode": "Decode (first to last token)",
           "decode_per_token": "Decode per token after the first"}


def _read(data: dict, otlp: bool) -> dict:
    # Absence means missing. None marks a present but unusable measurement.
    times = {}
    for name in ("queue_wait", "first_token", "first_chunk", "decode"):
        key = ("prefixwise." if otlp else "") + name + "_ns"
        if otlp and name == "first_chunk":
            key = _CHUNK
        if key not in data:
            continue
        value = data[key]
        if key == _CHUNK:
            value = round(value * 10**9) if type(value) is float and 0 <= value < 2**63 / 10**9 else None
        times[name] = value if type(value) is int and 0 <= value < 2**63 else None
    key = "gen_ai.usage.output_tokens" if otlp else "completion_tokens"
    if "first_token" in times and _count(data.get(key)) and data[key] == 0:
        times["first_token"] = None
    if "decode" in times:
        # The opt-in field requires one output sequence. A count across choices is not its length.
        choices = data.get("gen_ai.request.choice.count", 1) if otlp else 1
        if type(choices) is not int or choices != 1:
            times["decode"] = None
        if key in data:
            times["tokens"] = data[key] if _count(data[key]) else None
    return {"generation": times} if times else {}


def read_span(span: dict, attrs: dict) -> dict:
    return _read(attrs, True)


def read_ledger(row: dict) -> dict:
    return _read(row, False)


def _measure(row: dict) -> dict:
    values = row.get("generation", {}).copy()
    tokens = values.pop("tokens", None)
    total = row["duration_ns"]
    queue, first, decode = (values.get(k) for k in ("queue_wait", "first_token", "decode"))
    bad = {k for k, v in values.items() if v is not None and total is not None and v > total}
    if queue is not None and first is not None and queue > first:
        bad.update(("queue_wait", "first_token"))
    # Initial queueing is inside TTFT. Either interval must fit alongside decode.
    if total is not None and decode is not None:
        for name in ("first_token", "queue_wait"):
            if values.get(name) is not None and values[name] + decode > total:
                bad.update((name, "decode"))
    if decode is not None and (tokens == 0 or (tokens == 1 and decode != 0)):
        bad.add("decode")
    for name in bad:
        values[name] = None
    if "decode" in values:
        if values["decode"] is None or (tokens is None and "tokens" in row["generation"]):
            values["decode_per_token"] = None
        elif tokens is not None and tokens > 1:
            # Round to nearest ns using only integers, once per call, not once per token.
            intervals = tokens - 1
            values["decode_per_token"] = (decode + intervals // 2) // intervals
    return values


def summarize(loaded: dict, *, calls: list[dict] | None = None) -> dict:
    from . import execution, trace_file

    if any(loaded["gaps"].get(k) for k in trace_file._LINK_GAPS):
        return {}
    if calls is None:
        calls, _ = trace_file._model_calls(loaded)
    if loaded["source"] == "otlp":
        calls = [r for r in calls if r["operation"] in trace_file._MODEL_CALLS]
    if not any("generation" in r for r in calls):
        return {}
    samples = {name: [] for name in _LABELS}
    invalid = Counter()
    excluded = 0
    paired = {"first_token_longer": 0, "decode_longer": 0, "equal": 0}
    for row in calls:
        if row["failed"] or row["dropped"] or row["timing_invalid"]:
            excluded += 1
            continue
        values = _measure(row)
        for key, value in values.items():
            if value is None:
                invalid[key] += 1
            else:
                samples[key].append(value)
        first, decode = values.get("first_token"), values.get("decode")
        if first is not None and decode is not None:
            paired["first_token_longer" if first > decode else "decode_longer" if decode > first else "equal"] += 1
    metrics = {k: {**execution._distribution(v), "invalid": invalid[k],
                   "missing": len(calls) - excluded - len(v) - invalid[k]} for k, v in samples.items()}
    return {"calls": len(calls), "excluded": excluded, "unit": "ns", "metrics": metrics, "paired": paired}


def render(summary: dict, verbose: bool):
    from .registry import _ms

    if not summary:
        return
    eligible = summary["calls"] - summary["excluded"]
    yield f"Generation calls: {eligible:,} eligible, {summary['excluded']:,} excluded."
    for key, label in _LABELS.items():
        t = summary["metrics"][key]
        if not verbose and not t["samples"] and not t["invalid"]:
            continue
        ranks = ("p50", "p95", "p99") if verbose else ("p50", "p95")
        times = ", ".join(f"{p} {_ms(t[p])}" for p in ranks) if t["samples"] else "unknown"
        yield (f"  {label}: {times} ({t['samples']:,} measured, {t['missing']:,} missing, "
               f"{t['invalid']:,} invalid).")
    p = summary["paired"]
    if sum(p.values()):
        yield (f"  On the same calls: time to first token longer on {p['first_token_longer']:,}, "
               f"decode longer on {p['decode_longer']:,}, equal on {p['equal']:,}.")


def findings(summary: dict) -> list[dict]:
    from .trace_file import _n

    paired = summary.get("paired", {})
    count = sum(paired.values())
    if not count:
        return []
    if paired["decode_longer"] == count:
        what = "Decode took longer than time to first token"
        step = "Test a shorter output budget on comparable calls and check both quality and end-to-end latency."
    elif paired["first_token_longer"] == count:
        what = "Time to first token exceeded decode time"
        step = "Compare initial queue wait at similar input lengths. It is part of time to first token, not extra."
    else:
        return []
    return [{"what": f"{what} on {_n(count, 'call')} with both timings.", "next": step}]
