"""Read a dry run's ledger (and AgentX's per-request export) and print questions 2-3: linking and causes.

Usage: python experiments/agentx_dryrun/analyze.py LEDGER [AGENTX_ARTIFACT_DIR] [--spot N]
"""

from __future__ import annotations

import argparse
import collections
import json
import sqlite3
from pathlib import Path


def agentx_parents(artifacts: Path | None) -> dict[str, str | None]:
    """x_correlation_id -> its root agent's id for a subagent (agent_depth > 0), None for a main agent,
    from AgentX's profile_export.jsonl (1.0.14 records no parent id, only the root's)."""
    out: dict[str, str | None] = {}
    if not artifacts:
        return out
    for f in artifacts.rglob("profile_export.jsonl"):
        for line in f.read_text().splitlines():
            meta = json.loads(line).get("metadata", {})
            if meta.get("x_correlation_id"):
                out[meta["x_correlation_id"]] = meta.get("root_correlation_id") if meta.get("agent_depth") else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ledger")
    ap.add_argument("artifacts", nargs="?", type=Path)
    ap.add_argument("--spot", type=int, default=3)
    a = ap.parse_args()
    db = sqlite3.connect(a.ledger)
    rows = db.execute("select id, session_id, cause, prompt_tokens, cached_tokens, evidence, secondary_causes "
                      "from entries where status is null or status < 400 order by id").fetchall()
    parents = agentx_parents(a.artifacts)
    by_session = collections.defaultdict(list)
    for r in rows:
        by_session[r[1]].append(r)
    first = sum(1 for s in by_session.values() for r in s[:1])
    later_first_write = sum(1 for s in by_session.values() for r in s[1:] if r[2] == "first_write")
    first_not_fw = collections.Counter(s[0][2] for s in by_session.values())
    kinds = collections.Counter("subagent" if parents.get(sid) else ("main" if sid in parents else "unmatched")
                                for sid in by_session)
    print(f"requests={len(rows)} sessions={len(by_session)} (by AgentX role: {dict(kinds)})")
    print(f"first request of a session: {first} -> causes {dict(first_not_fw)}")
    print(f"later requests compared with a previous turn: {len(rows) - first}; "
          f"of them still first_write: {later_first_write}")
    print("\ncauses, all requests:")
    total = collections.Counter(r[2] for r in rows)
    for cause, n in total.most_common():
        print(f"  {cause:24} {n:6}  {100 * n / len(rows):5.1f}%")
    print("\ncauses, requests after a session's first:")
    later = collections.Counter(r[2] for s in by_session.values() for r in s[1:])
    for cause, n in later.most_common():
        print(f"  {cause:24} {n:6}  {100 * n / max(1, sum(later.values())):5.1f}%")
    tok = sum(r[3] or 0 for r in rows)
    cached = sum(r[4] or 0 for r in rows)
    print(f"\nprompt tokens {tok}, cached {cached} ({100 * cached / max(1, tok):.1f}%)")
    print(f"\nspot check: the {a.spot} longest main-agent sessions and {a.spot} subagents")
    mains = sorted((s for s in by_session if parents.get(s) is None), key=lambda s: -len(by_session[s]))[:a.spot]
    subs = sorted((s for s in by_session if parents.get(s)), key=lambda s: -len(by_session[s]))[:a.spot]
    for sid in mains + subs:
        role = f"subagent, root {parents[sid][:8]}" if parents.get(sid) else "main"
        print(f"\n session {sid[:8]} ({role}), {len(by_session[sid])} requests")
        for r in by_session[sid][:12]:
            ev = (r[5] or "")[:110].replace("\n", " ")
            print(f"   #{r[0]:5} {r[2]:18} prompt={r[3]:7} cached={r[4]:7}  {ev}")


if __name__ == "__main__":
    main()
