"""Proxy overhead at AgentX sizes: replay captured AgentX bodies direct vs through `prefixwise serve`.

Bodies come from standin.py's STANDIN_DUMP (one JSONL per conversation, in send order). Each worker takes
whole conversations and sends every request twice, to the stand-in directly and through the proxy, in
alternating order; added latency = proxy total - direct total for the same body. The proxy's ledger and
the stand-in are shared with nothing else during the run.

Usage: python experiments/agentx_dryrun/replay.py DUMP_DIR --direct 8100 --proxy 8200 --concurrency 1
         [--conversations 16] [--bytes-per-token 4.0] [--out results.json]
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
from bench import call, ms, pct

BINS = ((44_000, "<44K"), (180_000, "44K-180K (p50 ~88K)"), (470_000, "180K-470K (p90 ~272K)"),
        (float("inf"), ">=470K (p99 ~675K)"))


def size_bin(tokens: float) -> str:
    return next(label for limit, label in BINS if tokens < limit)


def conversations(dump: Path, n: int) -> list[tuple[str, list[bytes]]]:
    """The n longest captured conversations (most requests), each as its bodies in send order."""
    files = sorted(dump.glob("*.jsonl"), key=lambda f: -len(f.read_bytes().splitlines()))[:n]
    return [(f.stem, [json.dumps(json.loads(line)["body"]).encode() for line in f.read_bytes().splitlines()])
            for f in files]


def run(convs, direct: int, proxy: int, concurrency: int, bytes_per_token: float) -> list[dict]:
    q: queue.Queue = queue.Queue()
    for c in convs:
        q.put(c)
    rows, lock = [], threading.Lock()

    def worker():
        while True:
            try:
                cid, bodies = q.get_nowait()
            except queue.Empty:
                return
            h = {"X-Correlation-ID": cid, "X-Session-ID": cid}  # what AgentX sends with the session switch on
            for i, body in enumerate(bodies):
                order = (direct, proxy) if i % 2 == 0 else (proxy, direct)
                res = {port: call(port, "/v1/chat/completions", body, h, timeout=300) for port in order}
                d, p = res[direct], res[proxy]
                assert d["status"] == 200 and p["status"] == 200, (cid, i, d.get("error"), p.get("status"))
                tokens = len(body) / bytes_per_token
                with lock:
                    rows.append({"cid": cid, "turn": i, "bytes": len(body), "tokens": tokens,
                                 "bin": size_bin(tokens), "direct": d["total"], "proxy": p["total"]})

    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return rows


def summary(rows: list[dict]) -> list[dict]:
    out = []
    for _, label in BINS + ((None, "all"),):
        sel = [r for r in rows if label == "all" or r["bin"] == label]
        if not sel:
            continue
        added = [r["proxy"] - r["direct"] for r in sel]
        out.append({"bin": label, "n": len(sel), "tokens_p50": round(pct([r["tokens"] for r in sel], .5)),
                    "direct_p50_ms": ms(pct([r["direct"] for r in sel], .5)),
                    "added_p50_ms": ms(pct(added, .5)), "added_p90_ms": ms(pct(added, .9)),
                    "added_p99_ms": ms(pct(added, .99))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump", type=Path)
    ap.add_argument("--direct", type=int, required=True)
    ap.add_argument("--proxy", type=int, required=True)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--conversations", type=int, default=16)
    ap.add_argument("--bytes-per-token", type=float, default=4.0)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    convs = conversations(a.dump, a.conversations)
    rows = run(convs, a.direct, a.proxy, a.concurrency, a.bytes_per_token)
    table = summary(rows)
    print(f"concurrency={a.concurrency} conversations={len(convs)} requests={len(rows)}")
    print(f"{'bin':24} {'n':>5} {'tok p50':>8} {'direct p50':>11} {'added p50':>10} {'p90':>8} {'p99':>8}")
    for t in table:
        print(f"{t['bin']:24} {t['n']:5} {t['tokens_p50']:8} {t['direct_p50_ms']:9} ms {t['added_p50_ms']:8} ms "
              f"{t['added_p90_ms']:6} ms {t['added_p99_ms']:6} ms")
    if a.out:
        a.out.write_text(json.dumps({"summary": table, "rows": rows}))


if __name__ == "__main__":
    main()
