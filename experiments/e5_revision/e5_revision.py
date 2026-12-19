"""E5 revision: fingerprint ablation, harder injections, threshold sensitivity and a third-party baseline.

Everything runs against mock caches, never an engine or a paid API. Product code (src/prefixwise) is
not changed: the ablation and the threshold values are applied in memory, by this harness only, and
each is undone when its run ends (`fingerprints`, `threshold`).

  python3 experiments/e5_revision/e5_revision.py ablation   # run 1: E5's 441 changes, three fingerprint modes
  python3 experiments/e5_revision/e5_revision.py hard       # run 2: pairs, cosmetic+real, a capped cache
  python3 experiments/e5_revision/e5_revision.py sweep      # run 3: each fixed constant at ~5 values
  python3 experiments/e5_revision/e5_revision.py baseline   # run 4: prefixcash on the same request bodies
  python3 experiments/e5_revision/e5_revision.py canonical  # run 5: true re-serializations, three fingerprint modes

Traffic is generated in advance from fixed seeds (`e5_events`, `injection_events`, `capped_events`), so
every mode and every threshold value sees the same requests. `e5_events(seed=1)` draws exactly what
`e5_scale.py --mock --limit 150 --turns 10 --seed 1` draws (the paper's 441 changes).
"""

from __future__ import annotations

import __future__
import argparse
import collections
import contextlib
import copy
import dataclasses
import datetime
import inspect
import json
import math
import random
import sys
import tempfile
import textwrap
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "e5_scale"))

import e5_scale as E  # noqa: E402
from prefixwise import classifier, collector, details  # noqa: E402
from prefixwise.collector import Collector  # noqa: E402
from prefixwise.fingerprint import Fingerprinter  # noqa: E402
from prefixwise.proxy import PrefixwiseProxy  # noqa: E402

MODEL = "Qwen/Qwen3-4B"  # e5_scale's default; only a label for the mock
CHANGE_CAUSES = E.CHANGE_CAUSES
WASTE = E.WASTE


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """95% Wilson score interval for k of n."""
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (0.0 if k == 0 else (c - h) / d), (1.0 if k == n else (c + h) / d)


def frac(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n}" if n == 0 else f"{k}/{n} [{lo * 100:.1f}, {hi * 100:.1f}]"


# -- run 1: the fingerprint ablation ----------------------------------------------------------------

@contextlib.contextmanager
def fingerprints(mode: str):
    """`full`: the product's three hashes. `raw`: every hash replaced by the raw one; `canonical`: every
    hash replaced by the canonical one (no masked hash). The unspaced hash, which decides no cause,
    is dropped in both ablations so no other form leaks in."""
    if mode == "full":
        yield
        return
    assert mode in ("raw", "canonical"), mode
    orig = Fingerprinter.fingerprint_block

    def one_hash(self, role, index, value):
        f = orig(self, role, index, value)
        keep = f.raw if mode == "raw" else f.canonical
        return dataclasses.replace(f, raw=keep, canonical=keep, masked=keep, unspaced="")

    Fingerprinter.fingerprint_block = one_hash
    try:
        yield
    finally:
        Fingerprinter.fingerprint_block = orig


# -- run 3: threshold patches ----------------------------------------------------------------------

def patch_source(func, *pairs: tuple[str, str]):
    """`func`'s code compiled from its own source with each (old, new) replaced exactly once. Asserts
    every `old` occurs exactly once, so a moved or renamed rule fails loudly instead of sweeping nothing."""
    src = textwrap.dedent(inspect.getsource(func))
    for old, new in pairs:
        assert src.count(old) == 1, f"{func.__qualname__}: {old!r} occurs {src.count(old)} times"
        src = src.replace(old, new)
    ns: dict = {}
    exec(compile(src, inspect.getsourcefile(func), "exec", flags=__future__.annotations.compiler_flag,
                 dont_inherit=True), func.__globals__, ns)
    return ns[func.__name__].__code__


DEFAULTS = {"retry_window": 60, "half_read": 0.5, "own_half": classifier.HIT_SHARE,  # (read at import: the product's own)
            "served_all_unit": classifier.READ_GRANULARITY, "lookback": details.LOOKBACK_POSITIONS,
            "lane_threads": collector.LANE_THREADS}


@contextlib.contextmanager
def threshold(name: str, value):
    """One fixed constant at another value, in memory, for the length of the block."""
    attrs, codes = [], []
    if name == "retry_window":  # classify's rule 9: identical bytes within 60 s
        attrs = [(classifier, "_E_RETRY", value)]
        codes = [(classifier.classify, patch_source(classifier.classify,
                                                    ("curr.gap_seconds < 60:", "curr.gap_seconds < _E_RETRY:")))]
    elif name == "half_read":  # the paper's rule: at least half the shorter of the two prompts (rule 6, and the
        # collector's same test on a request sent before the compared turn finished). Not the engine join's.
        attrs = [(classifier, "_E_HALF", value), (collector, "_E_HALF", value)]
        codes = [(classifier.classify, patch_source(classifier.classify,
                                                    ("reusable * 0.5:", "reusable * _E_HALF:"))),
                 (Collector._ingest_locked, patch_source(Collector._ingest_locked,
                                                         ("cached_tokens < 0.5 * (min(", "cached_tokens < _E_HALF * (min(")))]
    elif name == "own_half":  # half of the request's own prompt: no previous turn, a new conversation, an earlier point
        attrs = [(classifier, "HIT_SHARE", value)]
        codes = [(classifier.own_read, patch_source(classifier.own_read,
                                                    ("cached_tokens >= 0.5 *", "cached_tokens >= HIT_SHARE *")))]
    elif name == "served_all_unit":  # the reporting unit with no block size known (the mock has no KV events)
        attrs = [(classifier, "READ_GRANULARITY", value)]
    elif name == "lookback":
        attrs = [(details, "LOOKBACK_POSITIONS", value), (details, "LOOKBACK_CLAIM", value + 2)]
    elif name == "lane_threads":
        attrs = [(collector, "LANE_THREADS", value)]
    else:
        raise ValueError(name)
    saved_attrs = [(mod, a, getattr(mod, a, None), hasattr(mod, a)) for mod, a, _ in attrs]
    saved_codes = [(f, f.__code__) for f, _ in codes]
    for mod, a, v in attrs:
        setattr(mod, a, v)
    for f, code in codes:
        f.__code__ = code
    try:
        yield
    finally:
        for f, code in saved_codes:
            f.__code__ = code
        for mod, a, v, had in saved_attrs:
            setattr(mod, a, v) if had else delattr(mod, a)


# -- mock caches and the proxy ---------------------------------------------------------------------

class Clock:
    """The proxy's clock, advanced by the harness: gaps between requests are simulated, not slept."""

    def __init__(self):
        self.t = 1_797_000_000.0

    def time(self) -> float:
        return self.t


def _lcp(a: str, b: str) -> int:
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:  # binary search on slices: C-speed comparisons
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


class CappedCache:
    """A shared prefix cache with a capacity: the latest prompt of each conversation (keyed by its
    opening), least recently used dropped first once their total passes `cap_tokens` (4 chars a
    token). A request reads the longest prefix it shares with any held prompt, in 16-token blocks.
    shortcut: whole prompts are evicted and shared prefixes are counted once per prompt, not per block;
    a block-level LRU would be closer to an engine, worth it only if this set is used for engine claims."""

    def __init__(self, cap_tokens: int):
        self.cap = cap_tokens * 4
        self.entries: collections.OrderedDict[str, str] = collections.OrderedDict()
        self.evicted: set[str] = set()

    def lookup(self, text: str, key: str | None = None) -> tuple[int, bool]:
        """(tokens read, this conversation's previous prompt was evicted since it was sent)."""
        key = key if key is not None else text[:64]
        was_evicted = key in self.evicted
        common = max((_lcp(text, t) for t in self.entries.values()), default=0)
        self.entries[key] = text
        self.entries.move_to_end(key)
        self.evicted.discard(key)
        while len(self.entries) > 1 and sum(map(len, self.entries.values())) > self.cap:
            self.evicted.add(self.entries.popitem(last=False)[0])
        return min(len(text) // 4, (common // 4) // 16 * 16), was_evicted


def _response(body: dict, prompt: int, cached: int) -> dict:
    return {"id": "chatcmpl-e5r", "object": "chat.completion", "model": body["model"],
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": 1,
                      "prompt_tokens_details": {"cached_tokens": cached}}}


def _opening(body: dict) -> str:
    return json.dumps([m for m in body["messages"] if m["role"] != "system"][:1], sort_keys=True)


def _proxy(serve, clock: Clock, tmp: str) -> PrefixwiseProxy:
    proxy = PrefixwiseProxy(ledger_path=str(Path(tmp) / "ledger.db"), mock=False, upstream_url="http://e5-mock.invalid",
                            engine="vllm", kv_events="", fixes=(), otel="", collector_url="")
    proxy._forward = lambda provider, body, rid, sid, headers, api="chat", **kw: (200, serve(sid, body))
    proxy.clock = clock
    return proxy


def _cause(c) -> str | None:
    return None if c is None else getattr(c, "value", c)


def classify_pair(a: dict, b: dict, mode: str = "full", gap: float = 1, cached: int | None = None) -> str:
    """The verdict on `b` sent `gap` seconds after `a` in one session, against e5_scale's mock cache
    (or with `cached` tokens read, when given)."""
    pc, clock, n = E.PrefixCache(), Clock(), []

    def serve(sid, body):
        r = pc.serve(sid, body)
        n.append(1)
        if cached is not None and len(n) == 2:
            r["usage"]["prompt_tokens_details"]["cached_tokens"] = cached
        return r

    with fingerprints(mode), tempfile.TemporaryDirectory() as tmp:
        proxy = _proxy(serve, clock, tmp)
        proxy.handle("openai", copy.deepcopy(a), {"x-prefixwise-session-id": "pair"})
        clock.t += gap
        _, entry = proxy.handle("openai", copy.deepcopy(b), {"x-prefixwise-session-id": "pair"})
        proxy.close()
    return _cause(entry.cause)


def drive(events: list[dict], mode: str = "full", cap_tokens: int | None = None) -> list[dict]:
    """Send every event through a fresh proxy, 1 s apart, against e5_scale's per-session mock cache, or a
    `CappedCache` when `cap_tokens` is given. One row per event: its labels and the verdict."""
    clock = Clock()
    pc = E.PrefixCache() if cap_tokens is None else None
    cc = CappedCache(cap_tokens) if cap_tokens is not None else None
    last = {}

    def serve(sid, body):
        if pc is not None:
            last["evicted"] = False
            return pc.serve(sid, body)
        text = E.PrefixCache.render(body)
        cached, last["evicted"] = cc.lookup(text, _opening(body))
        return _response(body, max(1, len(text) // 4), cached)

    rows = []
    with fingerprints(mode), tempfile.TemporaryDirectory() as tmp:
        proxy = _proxy(serve, clock, tmp)
        for e in events:
            clock.t += 1
            _, entry = proxy.handle("openai", copy.deepcopy(e["body"]), {"x-prefixwise-session-id": e["sid"]})
            row = {k: v for k, v in e.items() if k != "body"}
            row.update(cause=_cause(entry.cause) if entry else None,
                       secondary=[s for s in (entry.secondary_causes or "").split(",") if s] if entry else [],
                       detail=entry.detail if entry else None, evidence=entry.evidence if entry else None,
                       prompt=entry.prompt_tokens if entry else None, cached=entry.cached_tokens if entry else None,
                       mock_evicted=last.get("evicted", False))
            rows.append(row)
        proxy.close()
    return rows


# -- traffic -----------------------------------------------------------------------------------------

def _event(sid: str, body: dict, label: str, info: dict | None = None, **kw) -> dict:
    return {"sid": sid, "body": body, "label": label, "kinds": (info or {}).get("kinds", []),
            "expected": (info or {}).get("expected", label),
            "secondary_expected": (info or {}).get("secondary_expected", []), **kw}


def e5_events(seed: int = 1, limit: int = 150, turns: int = 10, change_rate: float = 0.35) -> list[dict]:
    """E5's generated set, drawn in e5_scale.run's exact order (same seed, same requests)."""
    rng = random.Random(seed)
    convs = [E.generated(rng, turns) for _ in range(limit)]
    out = []
    for ci, conv in enumerate(convs):
        state = E.State(conv, rng)
        for k in range(turns):
            label = "first_write" if k == 0 else "none"
            if k > 0 and rng.random() < change_rate:
                change = rng.choice(E.CHANGES)
                if E.mutate(state, change, rng):
                    label = change
            body = state.next_body(MODEL)
            if body is None:
                break
            out.append(_event(f"e5-{seed}-{ci}", body, label, set="e5"))
    return out


COSMETIC = {  # (b): a cosmetic and a real change in the same block, and one cosmetic-only control
    "system_cosmetic_edit": "system_edit",        # timestamp changed + a sentence inserted
    "tool_cosmetic_edit": "tool_catalog_change",  # one tool's keys reordered + its description edited
    "message_cosmetic_edit": "history_edit",      # whitespace added + a word changed in a user message
    "result_cosmetic_edit": "tool_result_mutation",  # whitespace added + text appended in a tool result
    "tool_key_reserialize": "tool_reserialize",   # control: one tool's keys reordered, nothing else
}
EXPECTED_OF = {**{c: c for c in E.CHANGES}, **COSMETIC}
SAME_BLOCK = {frozenset({"volatile_system", "system_edit"}): "system_edit",
              frozenset({"tool_reserialize", "tool_catalog_change"}): "tool_catalog_change"}


def mutate2(state, kind: str, rng: random.Random) -> bool:
    """e5_scale.mutate, plus the cosmetic kinds of run 2 (b)."""
    if kind in E.CHANGES:
        return E.mutate(state, kind, rng)
    if kind == "system_cosmetic_edit":
        E.mutate(state, "volatile_system", rng)
        head, tail = state.system.rsplit("Current time: ", 1)
        state.system = head + "Prefer small diffs. Current time: " + tail
    elif kind in ("tool_cosmetic_edit", "tool_key_reserialize"):
        fn = rng.choice(state.tools)["function"]
        items = list(fn.items())
        fn.clear()
        fn.update(reversed(items))
        if kind == "tool_cosmetic_edit":
            fn["description"] += " Faster now."
    elif kind == "message_cosmetic_edit":
        users = [i for i, m in enumerate(state.msgs[:-1]) if m["role"] == "user"]
        if not users:
            return False
        m = state.msgs[rng.choice(users)]
        m["content"] = m["content"].replace("Step", "Stage", 1) + "\n"
    elif kind == "result_cosmetic_edit":
        results = [i for i, m in enumerate(state.msgs) if m["role"] == "tool"]
        if not results:
            return False
        m = state.msgs[rng.choice(results)]
        m["content"] = m["content"].replace("output:", "output:\n", 1) + " [re-rendered]"
    else:
        raise ValueError(kind)
    return True


def _snap(state) -> tuple:
    # (serialized: dict equality ignores key order, and a key-order change is a change on the wire)
    return state.system, json.dumps(state.tools), [json.dumps(m) for m in state.msgs]


def _where(before: tuple, after: tuple) -> tuple[int, int] | None:
    """Where a change sits in the prefix as an engine renders it: system (0), tools (1), then the
    conversation by message position (2, i). None when nothing changed."""
    if before[0] != after[0]:
        return 0, 0
    if before[1] != after[1]:
        return 1, 0
    i = next((i for i, (a, b) in enumerate(zip(before[2], after[2])) if a != b), None)
    return None if i is None else (2, i)


def inject(state, kinds: list[str], rng: random.Random) -> dict | None:
    """Apply `kinds` in order. The expected verdict is the cause of the change first in prefix order
    (the stronger one when two share a block); the others are expected as secondary causes. None if
    a kind could not be applied (the state may then be half-changed: discard it)."""
    wheres = []
    for k in kinds:
        before = _snap(state)
        if not mutate2(state, k, rng):
            return None
        w = _where(before, _snap(state))
        if w is None:
            return None
        wheres.append(w)
    first = min(wheres)
    here = [EXPECTED_OF[k] for k, w in zip(kinds, wheres) if w == first]
    expected = here[0] if len(here) == 1 else SAME_BLOCK[frozenset(here)]
    return {"kinds": list(kinds), "expected": expected,
            "secondary_expected": [EXPECTED_OF[k] for k, w in zip(kinds, wheres) if w != first]}


PAIRS = [(a, b) for a in E.CHANGES for b in E.CHANGES if a != b]  # 30 ordered pairs


def injection_events(name: str, specs: list[list[str]], seed: int, turns: int = 10) -> list[dict]:
    """One generated conversation per spec, the spec's kinds injected together at one random turn (3 or
    later, so there is history to edit); every other turn appends. Redrawn when a kind cannot apply."""
    rng = random.Random(seed)
    out = []
    for n, kinds in enumerate(specs):
        while True:
            state = E.State(E.generated(rng, turns), rng)
            at, seq, ok = rng.randrange(3, turns), [], True
            for k in range(turns):
                label, info = ("first_write" if k == 0 else "none"), None
                if k == at:
                    info = inject(state, kinds, rng)
                    if info is None:
                        ok = False
                        break
                    label = "+".join(kinds)
                body = state.next_body(MODEL)
                if body is None:
                    break
                seq.append(_event(f"{name}-{seed}-{n}", body, label, info, set=name))
            if ok:
                out.extend(seq)
                break
    return out


def pair_events(seed: int = 2, reps: int = 5) -> list[dict]:
    return injection_events("pairs", [list(p) for _ in range(reps) for p in PAIRS], seed)


def cosmetic_events(seed: int = 3, reps: int = 15) -> list[dict]:
    return injection_events("cosmetic", [[k] for _ in range(reps) for k in COSMETIC], seed)


def capped_events(seed: int = 4, n_conv: int = 120, per_session: int = 12, turns: int = 10,
                  change_rate: float = 0.08, retry_rate: float = 0.05) -> list[dict]:
    """(c): 120 conversations, 12 to a session (parallel subagents), interleaved at random so they
    compete for a capped cache. One change at a time at E5's kinds, and now and then the same request
    sent again (a client retry), which lands wherever the interleaving puts it."""
    rng = random.Random(seed)
    seqs = []
    for ci in range(n_conv):
        state, sid, seq = E.State(E.generated(rng, turns), rng), f"capped-{seed}-{ci // per_session}", []
        for k in range(turns):
            label, info = ("first_write" if k == 0 else "none"), None
            if k > 0 and rng.random() < change_rate:
                info = inject(state, [rng.choice(E.CHANGES)], rng)
                label = info["expected"] if info else label
            body = state.next_body(MODEL)
            if body is None:
                break
            seq.append(_event(sid, body, label, info, set="capped", conv=ci))
            if k > 0 and rng.random() < retry_rate:
                seq.append(_event(sid, copy.deepcopy(body), "retry", set="capped", conv=ci))
        seqs.append(seq)
    out, pos, live = [], [0] * n_conv, list(range(n_conv))
    while live:
        ci = rng.choice(live)
        out.append(seqs[ci][pos[ci]])
        pos[ci] += 1
        if pos[ci] == len(seqs[ci]):
            live.remove(ci)
    return out


CAP_TOKENS = 100_000  # near the cap: 284 of 1,254 requests find their previous prompt evicted (40k: 723; see the run record)


# -- scoring -------------------------------------------------------------------------------------------

def outcome(row: dict) -> str:
    exp, c = row["expected"], row["cause"]
    if c == exp:
        return "named"
    if c in CHANGE_CAUSES:
        return "other_cause"
    if c == "none" and exp in row["secondary"]:
        return "seen_nothing_lost"
    return "missed"


def change_rows(rows):
    return [r for r in rows if r["label"] not in ("none", "first_write", "retry") and r["cause"] is not None]


def per_kind(rows, key="expected") -> dict:
    out = {}
    for r in change_rows(rows):
        d = out.setdefault(r[key], collections.Counter())
        d["n"] += 1
        d[outcome(r)] += 1
        d["verdict:" + str(r["cause"])] += 1
    return out


def false_alarms(rows) -> tuple[int, int]:
    growth = [r for r in rows if r["label"] == "none" and r["cause"] is not None]
    return sum(r["cause"] in CHANGE_CAUSES or r["cause"] in WASTE for r in growth), len(growth)


def kind_table(rows, key="expected") -> list[str]:
    lines = ["| kind | n | named | as another cause | seen, nothing lost | missed | verdicts |",
             "|---|---:|---|---|---|---|---|"]
    for kind, d in sorted(per_kind(rows, key).items()):
        n = d["n"]
        verdicts = ", ".join(f"{k[8:]} {v}" for k, v in sorted(d.items()) if k.startswith("verdict:"))
        lines.append(f"| {kind} | {n} | {frac(d['named'], n)} | {frac(d['other_cause'], n)} | "
                     f"{frac(d['seen_nothing_lost'], n)} | {frac(d['missed'], n)} | {verdicts} |")
    tot = change_rows(rows)
    c = collections.Counter(outcome(r) for r in tot)
    fa, g = false_alarms(rows)
    lines += [f"| **all** | {len(tot)} | {frac(c['named'], len(tot))} | {frac(c['other_cause'], len(tot))} | "
              f"{frac(c['seen_nothing_lost'], len(tot))} | {frac(c['missed'], len(tot))} | |",
              "", f"False alarms on append-only turns (a change or waste cause): {frac(fa, g)}"]
    return lines


# -- runs ----------------------------------------------------------------------------------------------

MODES = ("full", "raw", "canonical")


def run_ablation(out: Path) -> str:
    events = e5_events()
    lines = ["# Run 1: fingerprint ablation on E5's generated set (seed 1, 150 conversations)", ""]
    res = {}
    for mode in MODES:
        rows = drive(events, mode)
        res[mode] = rows
        lines += [f"## {mode}", "", f"{len(rows)} requests, {sum(r['cause'] is None for r in rows)} errors", "",
                  *kind_table(rows), ""]
    _save(out, "ablation", res)
    return "\n".join(lines)


def _sets():
    return {"pairs": (pair_events(), None), "cosmetic": (cosmetic_events(), None),
            "capped": (capped_events(), CAP_TOKENS)}


def run_hard(out: Path) -> str:
    lines = ["# Run 2: harder injections", ""]
    res = {}
    for name, (events, cap) in _sets().items():
        for mode in MODES:
            rows = drive(events, mode, cap)
            res[f"{name}/{mode}"] = rows
            lines += [f"## {name}, {mode}", "", f"{len(rows)} requests"
                      + (f", cache cap {cap:,} tokens" if cap else ""), "", *kind_table(rows), ""]
            if name == "pairs":
                two = [r for r in change_rows(rows) if r["secondary_expected"]]
                rec = sum(all(s in r["secondary"] for s in r["secondary_expected"]) for r in two)
                lines += [f"Secondary cause recorded (pairs in different blocks): {frac(rec, len(two))}", "",
                          *kind_table(rows, key="label"), ""]
            if name == "capped":
                ev = [r for r in rows if r["mock_evicted"]]
                lines += [f"Requests whose previous prompt the mock had evicted: {frac(len(ev), len(rows))}", "",
                          "### evicted by the mock", "", *kind_table(ev), "",
                          "Verdicts on evicted append-only turns: " + _counts(r for r in ev if r["label"] == "none"),
                          "Verdicts on retries: " + _counts(r for r in rows if r["label"] == "retry"),
                          "Verdicts on first turns (a new conversation in a shared session): "
                          + _counts(r for r in rows if r["label"] == "first_write"), ""]
    _save(out, "hard", res)
    return "\n".join(lines)


def _counts(rows) -> str:
    c = collections.Counter(r["cause"] for r in rows)
    return ", ".join(f"{k} {v}" for k, v in c.most_common()) or "(none)"


SWEEPS = {"retry_window": [15, 30, 45, 60, 90, 120], "half_read": [0.3, 0.4, 0.5, 0.6, 0.7],
          "own_half": [0.3, 0.4, 0.5, 0.6, 0.7],
          "served_all_unit": [0, 16, 32, 64, 128, 256], "lookback": [10, 15, 20, 25, 30],
          "lane_threads": [2, 4, 8, 12, 16, 64]}


def run_sweep(out: Path) -> str:
    sets = {"e5": (e5_events(), None), **_sets()}
    base = {name: drive(ev, "full", cap) for name, (ev, cap) in sets.items()}
    lines = ["# Run 3: threshold sensitivity (full fingerprints; one constant moved at a time)", "",
             "Traffic: " + ", ".join(f"{n} {len(ev)} requests" for n, (ev, _) in sets.items()), ""]
    res = {}
    for name, values in SWEEPS.items():
        lines += [f"## {name} (default {DEFAULTS[name]})", "",
                  "| value | verdicts changed | details changed | changes named | false alarms | transitions |",
                  "|---|---:|---:|---|---|---|"]
        for v in values:
            with threshold(name, v):
                rows = {n: drive(ev, "full", cap) for n, (ev, cap) in sets.items()}
            flat = [r for n in sets for r in rows[n]]
            flat0 = [r for n in sets for r in base[n]]
            moved = collections.Counter((a["cause"], b["cause"]) for a, b in zip(flat0, flat) if a["cause"] != b["cause"])
            detail = sum(a["cause"] == b["cause"] and a["detail"] != b["detail"] for a, b in zip(flat0, flat))
            ch = change_rows(flat)
            named = sum(outcome(r) == "named" for r in ch)
            fa, g = false_alarms(flat)
            tr = "; ".join(f"{a}→{b} {k}" for (a, b), k in moved.most_common(6)) or "-"
            mark = " (default)" if v == DEFAULTS[name] else ""
            lines.append(f"| {v}{mark} | {sum(moved.values())} of {len(flat)} | {detail} | {frac(named, len(ch))} | {frac(fa, g)} | {tr} |")
            res[f"{name}={v}"] = {"moved": {f"{a}->{b}": k for (a, b), k in moved.items()}, "details_changed": detail,
                                  "by_set": {n: sum(a["cause"] != b["cause"] for a, b in zip(base[n], rows[n])) for n in sets}}
        lines.append("")
    _save(out, "sweep", res)
    return "\n".join(lines)


# -- run 4: prefixcash ---------------------------------------------------------------------------------
# Mapping, written before any baseline result was looked at (committed ahead of the run):
# prefixcash compares the prompt text of consecutive calls in a session, word by word, and reports the
# first diverging word and what it looks like (a dynamic value: dynamic_*, high_entropy; otherwise
# content_change), plus cache_miss_despite_shared_prefix when usage shows no read at all. It has no
# notion of blocks or sections, so the section is taken from where its reported break falls in the
# prompt it was given (its own output, shared_prefix_words). Then:
#   no finding -> none; only cache_miss_despite_shared_prefix -> unexplained_miss (not a change cause);
#   break in the system prompt: a dynamic kind -> volatile_system, else system_edit;
#   break in the tools -> tools:unresolved (it cannot tell a reorder from a catalog change: right
#   section, no exact cause); break in a user or assistant message -> history_edit; in a tool message ->
#   tool_result_mutation.
# Two inputs: "as shipped", the prompt its own LiteLLM callback logs (prompt_from_messages: messages only,
# no tools); and "with tools", the system prompt, then the tools as JSON, then the messages, as the mock renders.

def map_prefixcash(kinds: list[str], where: str | None) -> str:
    change = [k for k in kinds if k != "cache_miss_despite_shared_prefix"]
    if not change:
        return "unexplained_miss" if kinds else "none"
    if where == "system":
        return "volatile_system" if any(k.startswith("dynamic_") or k == "high_entropy" for k in change) else "system_edit"
    if where == "tools":
        return "tools:unresolved"
    if where in ("user", "assistant"):
        return "history_edit"
    if where == "tool":
        return "tool_result_mutation"
    return "unlocated"


def _segments(body: dict, with_tools: bool) -> list[tuple[str, str]]:
    from prefixcash.diagnose.calls import prompt_from_messages
    segs = [(m["role"], prompt_from_messages([m])) for m in body["messages"]]
    # (the break is located by adding up words per segment: that holds only if this is its own rendering)
    assert "\n".join(s for _, s in segs) == prompt_from_messages(body["messages"])
    if with_tools:
        assert body["messages"][0]["role"] == "system"
        segs.insert(1, ("tools", "tools: " + json.dumps(body.get("tools") or [])))
    return segs


def run_baseline(out: Path) -> str:
    import prefixcash
    from prefixcash import diagnose_log
    from prefixcash.diagnose.tokens import tokenize
    sets = {"e5": (e5_events(), None), **_sets()}
    lines = [f"# Run 4: prefixcash {prefixcash.__version__} on the same request bodies", ""]
    res = {}
    for name, (events, cap) in sets.items():
        ours = drive(events, "full", cap)
        for with_tools in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "calls.jsonl"
                t0 = datetime.datetime(2026, 12, 18, tzinfo=datetime.timezone.utc)
                order = collections.defaultdict(list)
                with open(path, "w") as fh:
                    for i, (e, r) in enumerate(zip(events, ours)):
                        segs = _segments(e["body"], with_tools)
                        rec = {"provider": "openai", "model": MODEL, "session_id": e["sid"],
                               "ts": (t0 + datetime.timedelta(seconds=i)).isoformat(),
                               "usage": {"prompt_tokens": r["prompt"], "completion_tokens": 1,
                                         "prompt_tokens_details": {"cached_tokens": r["cached"]}}}
                        if with_tools:
                            rec["prompt"] = "\n".join(s for _, s in segs)
                        else:
                            rec["messages"] = e["body"]["messages"]
                        fh.write(json.dumps(rec) + "\n")
                        order[e["sid"]].append((i, segs))
                findings = diagnose_log(str(path))
            theirs = ["none"] * len(events)
            for sid, fs in findings.items():
                for f in fs:
                    i, segs = order[sid][f.call_index]
                    where, w = None, 0
                    if f.break_words:
                        for role, text in segs:
                            w += len(tokenize(text))
                            if f.shared_prefix_words < w:
                                where = role
                                break
                    theirs[i] = map_prefixcash([c.kind for c in f.causes], where)
            rows = [dict(r, cause=t) for r, t in zip(ours, theirs)]
            tag = f"{name}/{'with tools' if with_tools else 'as shipped'}"
            res[tag] = [{"label": r["label"], "expected": r["expected"], "ours": o["cause"], "prefixcash": r["cause"]}
                        for r, o in zip(rows, ours)]
            lines += [f"## {tag}", "", *_baseline_table(rows, ours), ""]
    _save(out, "baseline", res)
    return "\n".join(lines)


def _baseline_table(rows, ours) -> list[str]:
    lines = ["| kind | n | prefixcash names it | right section only (tools) | prefixcash: none | agrees with Prefixwise |",
             "|---|---:|---|---|---|---|"]
    by = collections.defaultdict(list)
    for r, o in zip(rows, ours):
        if o in change_rows([o]):
            by[r["expected"]].append((r, o))
    for kind, pairs in sorted(by.items()):
        n = len(pairs)
        lines.append(f"| {kind} | {n} | {frac(sum(r['cause'] == kind for r, _ in pairs), n)} | "
                     f"{frac(sum(r['cause'] == 'tools:unresolved' for r, _ in pairs), n)} | "
                     f"{frac(sum(r['cause'] == 'none' for r, _ in pairs), n)} | "
                     f"{frac(sum(r['cause'] == o['cause'] for r, o in pairs), n)} |")
    growth = [r for r, o in zip(rows, ours) if r["label"] == "none" and o["cause"] is not None]
    fa = sum(r["cause"] not in ("none", "unexplained_miss") for r in growth)
    um = sum(r["cause"] == "unexplained_miss" for r in growth)
    lines += ["", f"Append-only turns given a change cause: {frac(fa, len(growth))}; "
                  f"given only cache_miss_despite_shared_prefix: {frac(um, len(growth))}"]
    return lines


# -- run 5: true re-serializations, the canonical hash's own cases --------------------------------------
# Each kind changes the bytes of one part of the request and not its content. From the injected turn on,
# the client keeps sending it that way (a serializer changed), so later turns are append-only again.

def _reverse_keys(v):
    if isinstance(v, dict):
        return {k: _reverse_keys(x) for k, x in reversed(list(v.items()))}
    return [_reverse_keys(x) for x in v] if isinstance(v, list) else v


def _reverse_lists(v, key: str):
    """Every list under `key` (a JSON Schema `required` or `enum`) reversed, at any depth."""
    if isinstance(v, dict):
        return {k: (x[::-1] if k == key and isinstance(x, list) else _reverse_lists(x, key)) for k, x in v.items()}
    return [_reverse_lists(x, key) for x in v] if isinstance(v, list) else v


def _embedded(text: str, fn=lambda v: v, **dump) -> str:
    """`text` with the JSON between CONFIG= and END re-serialized: fn applied, dumped with `dump`."""
    head, rest = text.split("CONFIG=", 1)
    js, tail = rest.split(" END", 1)
    return head + "CONFIG=" + json.dumps(fn(json.loads(js)), **dump) + " END" + tail


def _nfd(text: str) -> str:
    return unicodedata.normalize("NFD", text)


TEXT_KINDS = {  # inside a string (a system prompt, a message): JSON carried as text, and the text itself
    "key_order": lambda t: _embedded(t, _reverse_keys),
    "whitespace": lambda t: _embedded(t, indent=2),
    "nfd": _nfd,
    "required": lambda t: _embedded(t, lambda v: _reverse_lists(v, "required")),
    "enum": lambda t: _embedded(t, lambda v: _reverse_lists(v, "enum")),
}
TOOL_KINDS = {  # a tool definition, as JSON in the request
    "key_order": _reverse_keys,
    "nfd": lambda t: {**t, "function": {**t["function"], "description": _nfd(t["function"]["description"])}},
    "required": lambda t: _reverse_lists(t, "required"),
    "enum": lambda t: _reverse_lists(t, "enum"),
}
RESER_KINDS = ([("tools", k) for k in TOOL_KINDS]
               + [(loc, k) for loc in ("system", "message") for k in ("object_key_order", *TEXT_KINDS)]
               + [("body", "separators")])


def reser_apply(body: dict, loc: str, kind: str, target: int | None) -> dict:
    """A copy of `body` with one re-serialization applied: to tool `target`, the system prompt (message 0), message
    `target`, or (`body`) the whole request written as other bytes and parsed back as every edge parses it."""
    body = copy.deepcopy(body)
    if loc == "body":
        assert kind == "separators", kind
        wire = json.dumps(body, indent=2, ensure_ascii=True).encode()  # other separators, \\u escapes, line breaks
        assert wire != json.dumps(body).encode()
        return json.loads(wire)  # (proxy.py _read_json, asgi.py: json.loads of the body bytes)
    if loc == "tools":
        body["tools"][target] = TOOL_KINDS[kind](body["tools"][target])
        return body
    i = 0 if loc == "system" else target
    m = body["messages"][i]
    if kind == "object_key_order":
        body["messages"][i] = dict(reversed(list(m.items())))
    else:
        m["content"] = TEXT_KINDS[kind](m["content"])
    return body


CFG = {"name": "lint", "strict": True, "schema": {"type": "object", "properties": {  # no digits: nothing masked
    "path": {"type": "string"}, "mode": {"type": "string", "enum": ["fast", "safe", "full"]}},
    "required": ["path", "mode"]}}
ACCENTS = " Résumé café, naïve rôle."  # NFC as written
EMBED = " CONFIG=" + json.dumps(CFG) + " END" + ACCENTS
# The taxonomy's cause for a re-serialized part, where it has one. The system prompt has none
# (volatile_system says a date or number changed; system_edit that the wording did), so any cause there is
# "another cause". A re-serialized whole body is not a change at all once parsed.
RESER_EXPECTED = {"tools": "tool_reserialize", "message": "history_edit", "system": "(no such cause)", "body": "none"}
HASHES = ("raw", "canonical", "masked", "unspaced")


def _differs(a: dict, b: dict) -> dict:
    """Per ablation mode, which of the hashes that mode keeps differ between two bodies (any block)."""
    from prefixwise.proxy import extract_blocks
    fa, fb = (Fingerprinter().fingerprint_blocks(extract_blocks(x, "openai")) for x in (a, b))
    diff = [h for h in HASHES if len(fa) != len(fb) or any(getattr(x, h) != getattr(y, h) for x, y in zip(fa, fb))]
    return {"full": diff, "raw": [h for h in diff if h == "raw"], "canonical": [h for h in diff if h == "canonical"]}


def reser_events(seed: int = 5, reps: int = 30, turns: int = 10) -> list[dict]:
    """One generated conversation per (kind, location), `reps` times. Its system prompt, user messages and tool
    descriptions carry accented words and its system prompt and user messages a JSON schema as text, its tools
    an `enum`. At one random turn (3 or later) the kind is applied, and kept on every later turn."""
    rng = random.Random(seed)
    out = []
    for n, (loc, kind) in enumerate(k for _ in range(reps) for k in RESER_KINDS):
        conv = E.generated(rng, turns)
        for m in conv:
            if m["role"] == "user":
                m["text"] += EMBED
        state = E.State(conv, rng)
        head, tail = state.system.rsplit("\nCurrent time: ", 1)
        state.system = head + EMBED + "\nCurrent time: " + tail
        for t in state.tools:
            t["function"]["description"] += ACCENTS
            t["function"]["parameters"]["properties"]["mode"] = {"type": "string", "enum": ["fast", "safe", "full"]}
        at, target, sid = rng.randrange(3, turns), None, f"reser-{seed}-{n}"
        for k in range(turns):
            body = state.next_body(MODEL)
            if body is None:
                break
            label, extra = ("first_write" if k == 0 else "none"), {}
            if k >= at:
                if target is None and loc == "tools":
                    target = rng.randrange(len(body["tools"]))
                elif target is None and loc == "message":  # an earlier user message, not the newest
                    target = rng.choice([i for i, m in enumerate(body["messages"][:-1]) if m["role"] == "user"])
                plain, body = body, reser_apply(body, loc, kind, target)
                if k == at:
                    label = f"{loc}:{kind}"
                    extra = {"differs": _differs(plain, body),
                             "mock_sees": E.PrefixCache.render(plain) != E.PrefixCache.render(body)}
            out.append(_event(sid, body, label, {"expected": RESER_EXPECTED[loc]} if extra else None,
                              set="reser", loc=loc, kind=kind, **extra))
    return out


def reser_outcome(row: dict, mode: str) -> str:
    """`invisible`: no hash this mode keeps differs and the mock's rendered prompt did not change either (the
    correct outcome for a no-op). No hash differs but the mock's prompt did: `missed` (the product cannot see a
    change the cache saw). Otherwise as `outcome`, where verdict `none` counts as nothing lost when a change
    cause is kept as secondary or the mock's rendered prompt did not change."""
    if not row["differs"][mode]:
        return "missed" if row["mock_sees"] else "invisible"
    if row["cause"] == row["expected"]:
        return "named"
    if row["cause"] in CHANGE_CAUSES:
        return "other_cause"
    if row["cause"] == "none" and (set(row["secondary"]) & CHANGE_CAUSES or not row["mock_sees"]):
        return "seen_nothing_lost"
    return "missed"


def run_canonical(out: Path) -> str:
    events = reser_events()
    hit = [e for e in events if e["label"] not in ("none", "first_write")]
    lines = ["# Run 5: true re-serializations, three fingerprint modes (seed 5, 30 conversations per kind)", "",
             f"{len(events)} requests, {len(hit)} injected", ""]
    res = {}
    for mode in MODES:
        rows = drive(events, mode)
        res[mode] = rows
        lines += [f"## {mode}", "", f"{sum(r['cause'] is None for r in rows)} errors", "",
                  "| location | kind | n | mock prompt changed | hashes that differ | named | as another cause | "
                  "seen, nothing lost | missed | invisible | verdicts |", "|---|---|---:|---|---|---|---|---|---|---|---|"]
        for loc, kind in RESER_KINDS:
            rs = [r for r in rows if r["label"] == f"{loc}:{kind}"]
            n, c = len(rs), collections.Counter(reser_outcome(r, mode) for r in rs)
            hashes = collections.Counter(",".join(r["differs"][mode]) or "-" for r in rs)
            lines.append(f"| {loc} | {kind} | {n} | {sum(r['mock_sees'] for r in rs)}/{n} | "
                         + "; ".join(f"{h} {k}" for h, k in hashes.most_common()) + " | "
                         + " | ".join(frac(c[o], n) for o in ("named", "other_cause", "seen_nothing_lost", "missed", "invisible"))
                         + " | " + _counts(rs) + " |")
        fa, g = false_alarms(rows)
        lines += ["", f"False alarms on append-only turns (a change or waste cause): {frac(fa, g)}", ""]
    _save(out, "canonical", res)
    return "\n".join(lines)


def _save(out: Path, name: str, res) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(res, indent=1, default=str))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", choices=["ablation", "hard", "sweep", "baseline", "canonical"])
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"))
    args = ap.parse_args(argv)
    text = {"ablation": run_ablation, "hard": run_hard, "sweep": run_sweep, "baseline": run_baseline,
            "canonical": run_canonical}[args.run](Path(args.out))
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
