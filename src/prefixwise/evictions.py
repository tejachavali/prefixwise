"""Eviction blame: from a recorded KV-event stream, how much prefill computed again what the engine had
evicted, who evicted whom, how soon an evicted block was needed again, and what an offload tier holding
evicted blocks for a while would have caught.

The recording is the engine's own stream (vLLM or SGLang KV events), one JSON line per ZMQ message:
{"t": receive time, "frames": [base64 of each frame]} (`record`, `prefixwise record-kv`). Hashes and
counts only: no token text is kept (token ids in the events are dropped on reading).

Blame is by order: an engine evicts to make room, then stores the request it admitted, so each removal
is charged to the session of the next store. shortcut: by order, not by request id (the events carry
none); under heavy concurrency a removal can be charged to a neighbour; join with the ledger's request
times if that matters."""

from __future__ import annotations

import base64
import gzip
import json
import time
from array import array
from collections import Counter
from pathlib import Path

from .engines import FULL_KINDS, GPU, named_event

HOLDS = (30, 60, 120, 300, 600)  # seconds an offload tier would keep evicted blocks


def read_recording(path, errors: list | None = None):
    """(engine timestamp, event) in stream order, from a recording (gzip or not), one at a time. A line that
    does not decode is skipped and counted in `errors` (a malformed batch never stops the reading)."""
    import msgspec

    decode = msgspec.msgpack.Decoder().decode
    path = Path(path)
    with open(path, "rb") as f:
        opener = gzip.open if f.read(2) == b"\x1f\x8b" else open
    with opener(path, "rt") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                batch = decode(base64.b64decode(json.loads(line)["frames"][-1]))  # [ts, events, dp_rank?]
                ts, evs = float(batch[0]), [named_event(ev) for ev in batch[1]]
            except Exception:
                if errors is not None:
                    errors.append(line[:80])
                continue
            for ev in evs:
                tokens = ev.pop("token_ids", None)  # never kept; only its length, for the page size
                if not ev.get("block_size") and tokens and ev.get("block_hashes"):
                    ev["block_size"] = max(1, len(tokens) // len(ev["block_hashes"]))
                yield ts, ev


def record(endpoint: str, path, seconds: float | None = None) -> dict:
    """Append an engine's KV-event stream to `path` until `seconds` pass (or forever, until interrupted).
    Returns {"messages", "gaps"}: gaps in the engine's sequence numbers mean messages were lost."""
    import zmq

    sock = zmq.Context.instance().socket(zmq.SUB)
    sock.setsockopt(zmq.SUBSCRIBE, b"")
    sock.setsockopt(zmq.RCVHWM, 0)  # never drop: this is the ground truth
    sock.setsockopt(zmq.LINGER, 0)
    if "[" in endpoint:
        sock.setsockopt(zmq.IPV6, 1)
    sock.connect(endpoint)
    end = None if seconds is None else time.monotonic() + seconds
    out = {"messages": 0, "gaps": 0}
    last = None
    try:
        with open(path, "a") as f:
            while end is None or time.monotonic() < end:
                if not sock.poll(100):
                    continue
                frames = sock.recv_multipart()
                if len(frames) >= 3:
                    seq = int.from_bytes(frames[-2], "big", signed=True)
                    if last is not None and seq > last + 1:
                        out["gaps"] += seq - last - 1
                    last = seq
                f.write(json.dumps({"t": time.time(), "frames": [base64.b64encode(x).decode() for x in frames]}) + "\n")
                f.flush()
                out["messages"] += 1
    finally:
        sock.close(0)
    return out


def _percentile(xs, q: float):
    return xs[int(q * (len(xs) - 1))] if xs else None


CLEARED = "(cache cleared)"


def analyze(events, holds=HOLDS) -> dict:
    """Facts from a stream of (time, event): GPU tier, full-attention groups only. Tokens are blocks times
    their block size (the last size seen, for a block stored before the recording began)."""
    # Per block only what is needed: whether it is on the GPU now, when it was removed (until stored again),
    # its size when not the usual, the first session that stored it, and whether another one did too.
    # shortcut: the maps grow with distinct blocks (~1 GB for 11M on a one-hour, one-GPU recording); for
    # fleet-scale recordings, analyse per engine or per time window.
    alive, removed_at, size, first_by, shared = set(), {}, {}, {}, set()
    usual = 1
    computed = recomputed = removed_tokens = shared_removed = uncharged = clears = reported_reuse = 0
    pending: list = []
    evictors: Counter = Counter()
    reuse_s, reuse_n = array("d"), array("q")  # seconds from removal to being stored again, tokens
    offload_seen = False
    first = last = None

    def charge(session) -> None:
        nonlocal pending
        for h in pending:
            evictors[session] += size.get(h, usual)
        pending = []

    for t, ev in events:
        kind = ev.get("type")
        if kind == "BlockStored" and ev.get("medium") not in GPU:
            offload_seen = True  # an offload tier: its restores come back as GPU stores
            continue
        if ev.get("medium") not in GPU or ev.get("kv_cache_spec_kind") not in FULL_KINDS:
            continue
        first = t if first is None else first
        last = t
        group = ev.get("group_idx") or 0
        hashes = [(group, h) for h in ev.get("block_hashes") or []]
        if kind == "BlockStored":
            block, session = ev.get("block_size") or usual, ev.get("session_id")
            usual = block
            for h in hashes:
                if block != 1:
                    size[h] = block
                if first_by.setdefault(h, session) != session:
                    shared.add(h)
                if h in alive:  # reported again, not computed (vLLM's "full" report mode)
                    reported_reuse += 1
                    continue
                alive.add(h)
                computed += block
                if h in removed_at:
                    reuse_s.append(t - removed_at.pop(h))
                    reuse_n.append(block)
                    recomputed += block
            charge(session)
        elif kind == "BlockRemoved":
            for h in hashes:
                if h not in alive and h in first_by:
                    continue  # removed already, not stored again since
                alive.discard(h)
                removed_at[h] = t
                n = size.get(h, usual)
                removed_tokens += n
                shared_removed += n if h in shared else 0
                pending.append(h)
        elif kind == "AllBlocksCleared":
            clears += 1
            for h in alive:
                removed_at[h] = t
                removed_tokens += size.get(h, usual)
                pending.append(h)
            alive.clear()
            charge(CLEARED)
    uncharged = sum(size.get(h, usual) for h in pending)
    secs = sorted(reuse_s)
    span = (last - first) if first is not None else 0.0
    rate = removed_tokens / span if span else 0.0
    hold_rows = []
    for T in holds:
        caught = sum(n for s, n in zip(reuse_s, reuse_n) if s <= T)
        hold_rows.append({"seconds": T, "caught_tokens": caught,
                          "caught_share": caught / recomputed if recomputed else 0.0,
                          "space_tokens": round(rate * T)})
    return {"computed_tokens": computed, "removed_tokens": removed_tokens, "recomputed_tokens": recomputed,
            "recomputed_share": recomputed / computed if computed else 0.0,
            "reuse_seconds": {"p10": _percentile(secs, .1), "p50": _percentile(secs, .5), "p90": _percentile(secs, .9)},
            "evictors": evictors.most_common(), "uncharged_tokens": uncharged,
            # Who else used a block shows only where the engine reports reused blocks (vLLM's full mode).
            "shared_share": (shared_removed / removed_tokens) if reported_reuse and removed_tokens else None,
            "clears": clears, "offload_seen": offload_seen, "seconds": span, "holds": hold_rows}


def render(r: dict) -> str:
    def n(x):
        return f"{x:,.0f}"

    def pct(x):
        return f"{100 * x:.0f}%"
    if not r["computed_tokens"]:
        return "No GPU blocks stored in this recording: nothing to say."
    lines = [f"{n(r['computed_tokens'])} prompt tokens computed in {r['seconds']:.0f} s; "
             f"{n(r['recomputed_tokens'])} ({pct(r['recomputed_share'])}) computed again blocks the engine had evicted."]
    if r["offload_seen"]:
        lines.append("An offload tier is on: blocks it restored to the GPU are counted as computed again here, "
                     "so these figures are an upper bound.")
    if r["clears"]:
        lines.append(f"The engine cleared its whole cache {r['clears']} time(s).")
    q = r["reuse_seconds"]
    if q["p50"] is not None:
        lines.append(f"Evicted blocks were needed again after median {q['p50']:.0f} s (10% within {q['p10']:.0f} s, "
                     f"90% within {q['p90']:.0f} s).")
    if r["evictors"]:
        lines.append("Who evicted (the session whose blocks came next):")
        for s, c in r["evictors"][:5]:
            lines.append(f"  {'(no session id)' if s is None else s}: {n(c)} tokens evicted ({pct(c / r['removed_tokens'])})")
    if r["uncharged_tokens"]:
        lines.append(f"  {n(r['uncharged_tokens'])} tokens removed after the last store: charged to no one.")
    if r["shared_share"] is not None:
        lines.append(f"Shared prefixes (blocks more than one session used): {pct(r['shared_share'])} of evictions.")
    if r["recomputed_tokens"]:
        lines.append("An offload tier that keeps evicted blocks for a while (a prediction: restoring costs time, "
                     "measure before relying on it):")
        for h in r["holds"]:
            lines.append(f"  {h['seconds']:>4} s: would catch {pct(h['caught_share'])} of what was computed again, "
                         f"needs about {n(h['space_tokens'])} tokens of space")
    lines.append(advice(r))
    return "\n".join(lines)


def advice(r: dict) -> str:
    """One recommendation, by explicit rules."""
    if r["recomputed_share"] < 0.1:
        return "Evictions cost little here: under 10% of computed tokens were computed again."
    named = [(s, c) for s, c in r["evictors"] if s is not None and s != CLEARED]
    if len(named) > 1 and named[0][1] > 0.5 * r["removed_tokens"]:
        return (f"One session caused most evictions ({named[0][0]}): give its traffic its own replica, or limit what "
                "it may cache.")
    best = next((h for h in r["holds"] if h["caught_share"] >= 0.8), None)
    who = " and no session dominates" if len(named) > 1 else ""
    if best is None:
        caught = max((h["caught_share"] for h in r["holds"]), default=0.0)
        return (f"The working set is larger than GPU memory{who}, and evicted blocks come back too late for an "
                f"offload tier to catch most of them (at best {100 * caught:.0f}%): add KV memory.")
    return (f"The working set is larger than GPU memory{who}: an offload tier keeping evicted blocks "
            f"{best['seconds']} s (about {best['space_tokens']:,} tokens of space) would have caught "
            f"{100 * best['caught_share']:.0f}% of what was computed again. Or add KV memory.")
