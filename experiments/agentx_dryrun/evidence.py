"""The run record's derived numbers. Usage: python3 evidence.py RUNS_DIR (ledgers, AgentX exports, replay JSON, RSS logs)."""
import json
import sqlite3
import statistics
import sys
from pathlib import Path

R = sys.argv[1]

def pct(xs, p):
    xs = sorted(xs); k = (len(xs) - 1) * p; lo = int(k); hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)

print("== P3: each session's first request that is not first_write, and later first_write")
seen = set()
for r in sqlite3.connect(f"{R}/p3.db").execute("select id, session_id, cause, prompt_tokens, cached_tokens, substr(evidence,1,90) from entries order by id"):
    first = r[1] not in seen; seen.add(r[1])
    if first != (r[2] == "first_write"):
        print("  FIRST" if first else "  LATER", *r)

print("== P3 by hand: AgentX's export for two sessions whose turn 1 is a later first_write")
ex = [json.loads(l)["metadata"] | {"pt": json.loads(l)["metrics"].get("usage_prompt_tokens", {}).get("value")}
      for l in Path(f"{R}/agx-p3/profile_export.jsonl").read_text().splitlines()]
for cid in ("4ac5c1e2", "41794aff"):
    s = sorted((m for m in ex if m["x_correlation_id"].startswith(cid)), key=lambda m: m["request_start_ns"])[:4]
    print(" ", cid, [(m["benchmark_phase"], m["source_kind"], m["turn_index"], m["pt"]) for m in s])

print("== P2: sessions not matched to AgentX")
c = sqlite3.connect(f"{R}/p2.db")
print(" ", c.execute("select session_id, count(*), status from entries where session_id not in (select distinct session_id from entries where length(session_id)=36) group by 1").fetchall())

print("== replay c=1: the 6 largest added latencies, and turn 0 vs later")
rows = json.loads(Path(f"{R}/replay-c1.json").read_text())["rows"]
for r in sorted(rows, key=lambda r: r["direct"] - r["proxy"])[:6]:
    print(f"  {r['cid'][:8]} turn={r['turn']} tokens={int(r['tokens'])} direct={r['direct']*1000:.1f} ms added={(r['proxy']-r['direct'])*1000:.1f} ms")
t0 = [r["proxy"] - r["direct"] for r in rows if r["turn"] == 0]
later = [r["proxy"] - r["direct"] for r in rows if r["turn"] > 0]
print(f"  turn 0: n={len(t0)} added p50={statistics.median(t0)*1000:.1f} ms; later: n={len(later)} p50={statistics.median(later)*1000:.1f} ms")

print("== ledger overhead_ms (Prefixwise's own time) by size; tokens = stand-in prompt_tokens * 4 / 3.76")
edges = [(0, 44000, "<44K"), (44000, 180000, "44K-180K"), (180000, 470000, "180K-470K"), (470000, 1e12, ">=470K"), (0, 1e12, "all")]
for db in ("p3", "replay-c1", "replay-c16"):
    rr = sqlite3.connect(f"{R}/{db}.db").execute("select prompt_tokens, overhead_ms from entries").fetchall()
    print(" ", db)
    for lo, hi, lab in edges:
        sel = [o for p, o in rr if lo <= p * 4 / 3.76 < hi]
        print(f"    {lab:10} n={len(sel):4} p50={pct(sel,.5):7.1f} p90={pct(sel,.9):7.1f} p99={pct(sel,.99):7.1f} ms")

print("== peak RSS of prefixwise serve (KB), from `ps -o rss=` samples")
for f in ("p2-rss.log", "p3-rss.log", "replay-c1-rss.log", "replay-c16-rss.log"):
    v = [int(l.split()[1]) for l in Path(f"{R}/{f}").read_text().splitlines() if len(l.split()) == 2]
    print(f"  {f:20} samples={len(v):4} peak={max(v)}")
