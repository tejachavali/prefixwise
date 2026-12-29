"""Read-only observations from a trace of prompt block IDs. A matching prefix is not evidence of a cache hit."""

from __future__ import annotations

import math
from itertools import groupby

from .pricing import MAX_USAGE_COUNT

MAX_BLOCKS = 65_536


def trace_entry(raw, line: int) -> dict | None:
    """A trace's timestamp orders requests within the file; it need not be a wall-clock time.

    Keep only the counts and IDs to compare. Integer and string IDs are distinct; never coerce a float
    (which may already have lost precision) or a bool (which compares equal to an integer).
    """
    if not isinstance(raw, dict):
        return None
    at, ids = raw.get("timestamp"), raw.get("hash_ids")
    if type(at) not in (int, float) or not 0 <= at < 2 ** 63 or not math.isfinite(at):
        return None
    prompt, output = raw.get("input_length"), raw.get("output_length")
    if type(prompt) is not int or not 0 < prompt <= MAX_USAGE_COUNT:
        return None
    if type(output) is not int or not 0 <= output <= MAX_USAGE_COUNT:
        return None
    if not isinstance(ids, list) or not 0 < len(ids) <= min(prompt, MAX_BLOCKS):
        return None
    if not all(type(i) is int and -(2 ** 63) <= i < 2 ** 64 or isinstance(i, str) and 0 < len(i) <= 256 for i in ids):
        return None
    # Only compare like units in the same namespace. Missing metadata is its own group,
    # never a wildcard for a declared scope or size. A truncated list may not start at block 0.
    scope, size = raw.get("scope"), raw.get("block_size")
    if "scope" in raw and not (isinstance(scope, str) and 0 < len(scope) <= 256):
        return None
    if raw.get("complete", True) is not True:
        return None
    if "block_size" in raw:
        if type(size) is not int or not 0 < size <= MAX_USAGE_COUNT:
            return None
        if len(ids) > (prompt + size - 1) // size or ("complete" in raw and len(ids) < prompt // size):
            return None
    cached = raw.get("cached_tokens")
    if "cached_tokens" in raw and (type(cached) is not int or not 0 <= cached <= prompt):
        return None
    return {"line": line, "timestamp": at, "input_length": prompt, "output_length": output,
            "hash_ids": ids, "cached_tokens": cached, "group": (scope, size)}


def summarize(entries: list[dict], skipped: int) -> dict:
    """Longest prefix shared with any earlier request, not just the previous one. Query a whole timestamp
    before inserting it: simultaneous arrivals cannot be evidence for each other. Each edge is a block ID
    below a particular prefix, so a match after the first difference does not count."""
    trees: dict = {}
    rows = []
    entries.sort(key=lambda e: e["timestamp"])
    for _, group in groupby(entries, key=lambda e: e["timestamp"]):
        batch = list(group)
        for entry in batch:
            node, shared = trees.get(entry["group"], {}), 0
            for block in entry["hash_ids"]:
                if block not in node:
                    break
                node = node[block]
                shared += 1
            rows.append({"line": entry["line"], "blocks": len(entry["hash_ids"]), "shared_blocks": shared,
                         "cached_tokens": entry["cached_tokens"]})
        for entry in batch:
            node = trees.setdefault(entry["group"], {})
            for block in entry["hash_ids"]:
                node = node.setdefault(block, {})
    reads = [r["cached_tokens"] for r in rows if r["cached_tokens"] is not None]
    return {"source": "block_trace", "imported": 0, "requests": len(rows), "skipped": skipped,
            "input_tokens": sum(e["input_length"] for e in entries),
            "output_tokens": sum(e["output_length"] for e in entries),
            "blocks": sum(r["blocks"] for r in rows), "shared_blocks": sum(r["shared_blocks"] for r in rows),
            "requests_with_cache_count": len(reads), "cached_tokens": sum(reads) if reads else None, "rows": rows}


def render(stats: dict) -> str:
    n = stats["requests_with_cache_count"]
    reads = (f"{stats['cached_tokens']:,} cached tokens reported by {n:,} of {stats['requests']:,} requests."
             if n else "Cache reads unknown: no cached_tokens counts.")
    return (f"Block trace: {stats['requests']:,} requests, {stats['input_tokens']:,} input tokens, "
            f"{stats['output_tokens']:,} output tokens. No ledger written.\n"
            f"{stats['shared_blocks']:,} of {stats['blocks']:,} blocks in prefixes shared with an earlier request "
            "in this file.\n" + reads + "\nOverlap alone shows neither a cache read nor the cause of a miss.")
