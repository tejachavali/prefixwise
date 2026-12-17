"""E-dynamo: Prefixwise in front of NVIDIA Dynamo, two real vLLM workers on one GPU.

Dynamo's frontend (round-robin; file discovery, no etcd or NATS) in front of two `dynamo.vllm` workers,
each publishing vLLM's KV events on its own port. Prefixwise runs in-process with --engine dynamo and
both workers' streams. Every turn asks Dynamo which worker served it (nvext.extra_fields worker_id), and
pins the worker with x-dynamo-worker-instance-id, so the ground truth is Dynamo's own answer.

Arms, each a fresh set of sessions:
  moved     header x-dynamo-session-id; turn 1 on worker A, turns 2 and 3 on B
            expect: turn 2 routing_miss, confirmed; turn 3 no routing_miss/evicted
  stayed    header x-dynamo-session-id; turns 1-2 on A        expect: turn 2 no routing_miss/evicted
  noheader  no session header; turn 1 on A, turn 2 on B       expect: no confirmed claim (Prefixwise has no session)

    python experiments/e_dynamo/e_dynamo.py --prefixwise . --model Qwen/Qwen3-1.7B --reps 5 --out e_dynamo.json
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

FRONT = "http://127.0.0.1:8000"
EVENTS = (20080, 20081)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefixwise", required=True, help="path to the prefixwise checkout")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out")
    ap.add_argument("--worker-args", default="--gpu-memory-utilization 0.42 --max-model-len 8192")
    ap.add_argument("--logs", default="/content/dynamo-logs")
    ap.add_argument("--mocker", action="store_true", help="Dynamo's mocker instead of vLLM (no GPU): a plumbing "
                    "check only, the mocker does not re-report reused blocks")
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(args.prefixwise, "experiments", "e_route"))
    from e_route import body, text
    from prefixwise.proxy import PrefixwiseProxy

    os.makedirs(args.logs, exist_ok=True)
    procs = []

    def start(name, cmd, env=None):
        log = open(os.path.join(args.logs, name + ".log"), "w")
        print("start", name, ":", " ".join(cmd), flush=True)
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}))

    def post(payload, headers=None):
        req = urllib.request.Request(FRONT + "/v1/chat/completions", json.dumps(payload).encode(),
                                     {"content-type": "application/json", **(headers or {})})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)

    def served(resp):
        w = ((resp or {}).get("nvext") or {}).get("worker_id") or {}
        return w.get("decode_worker_id")

    rows = []
    try:
        start("frontend", [sys.executable, "-m", "dynamo.frontend", "--http-port", "8000",
                           "--discovery-backend", "file", "--router-mode", "round-robin"])
        if args.mocker:
            start("mocker", [sys.executable, "-m", "dynamo.mocker", "--model-path", args.model, "--discovery-backend",
                             "file", "--num-workers", "2", "--block-size", "16",
                             "--zmq-kv-events-ports", ",".join(map(str, EVENTS))])
        if not args.mocker:  # once, before the workers: two workers downloading at once race on the cache lock
            from huggingface_hub import snapshot_download
            print("model:", snapshot_download(args.model), flush=True)
        for i, port in enumerate(() if args.mocker else EVENTS):
            cfg = json.dumps({"enable_kv_cache_events": True, "publisher": "zmq", "endpoint": f"tcp://*:{port}"})
            start(f"worker{i}", [sys.executable, "-m", "dynamo.vllm", "--model", args.model,
                                 "--discovery-backend", "file", *args.worker_args.split(), "--kv-events-config", cfg],
                  env={"DYN_SYSTEM_PORT": str(9091 + i),
                       # Colab has no ninja/nvcc to JIT-build FlashInfer's sampler; vLLM's own works (greedy here anyway)
                       "VLLM_USE_FLASHINFER_SAMPLER": os.environ.get("VLLM_USE_FLASHINFER_SAMPLER", "0")})
            time.sleep(20)  # let the first worker take its share of GPU memory before the second starts

        # Wait until Dynamo has served from two distinct workers (round-robin).
        workers, probe = [], {**body(args.model, "probe", ["hi"]), "nvext": {"extra_fields": ["worker_id"]}}
        deadline = time.time() + 1200
        while len(workers) < 2:
            if time.time() > deadline:
                raise SystemExit("FAIL: Dynamo never served from two workers; see " + args.logs)
            if any(p.poll() is not None for p in procs):
                raise SystemExit("FAIL: a Dynamo process exited; see " + args.logs)
            try:
                w = served(post(probe))
                if w is not None and w not in workers:
                    workers.append(w)
            except OSError:
                time.sleep(5)
        print("workers:", workers, flush=True)
        A, B = workers

        os.environ["PREFIXWISE_DYNAMO_SESSION_HEADER"] = ""
        pw = PrefixwiseProxy(upstream_url=FRONT, api_key="none", engine="dynamo",
                             kv_events=",".join(f"tcp://127.0.0.1:{p}" for p in EVENTS))
        time.sleep(2)
        print("prefixwise notes:", pw.engine_notes, flush=True)
        try:
            for arm, plan, named in (("moved", (A, B, B), True), ("stayed", (A, A), True), ("noheader", (A, B), False)):
                for rep in range(args.reps):
                    s = f"dyn-{arm}-{rep}-{time.time_ns()}"
                    system = text(hash(s) % 100000, 1500)
                    turns = [text(hash(s) % 1000 + k, 20) for k in range(len(plan))]
                    for t, pin in enumerate(plan, 1):
                        h = {"x-dynamo-worker-instance-id": str(pin)}
                        if named:
                            h["x-dynamo-session-id"] = s
                        req = {**body(args.model, system, turns[:t]), "nvext": {"extra_fields": ["worker_id"]}}
                        res, _ = pw.handle("openai", req, h)
                        rows.append({"arm": arm, "rep": rep, "turn": t, "pinned": pin,
                                     "served": served(res.get("response")), "status": res.get("status"),
                                     "cause": res.get("cause"), "evidence": res.get("evidence")})
                        time.sleep(0.5)
        finally:
            pw.engine_events.stop()
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                p.kill()

    for r in rows:
        print(f"{r['arm']:8} rep {r['rep']} turn {r['turn']} pinned {r['pinned']} served {r['served']} "
              f"status {r['status']} cause {r['cause']}  {(r['evidence'] or '')[:110]}")
    bad = lambda c: c in ("routing_miss", "evicted")  # noqa: E731
    conf = lambda r: r["cause"] == "routing_miss" and "confirm" in (r["evidence"] or "").lower()  # noqa: E731
    pinned_ok = all(r["served"] == r["pinned"] for r in rows)
    moved2 = [r for r in rows if r["arm"] == "moved" and r["turn"] == 2]
    moved3 = [r for r in rows if r["arm"] == "moved" and r["turn"] == 3]
    stayed2 = [r for r in rows if r["arm"] == "stayed" and r["turn"] == 2]
    nohdr2 = [r for r in rows if r["arm"] == "noheader" and r["turn"] == 2]
    checks = {
        "every turn served by the pinned worker (Dynamo's own answer)": pinned_ok,
        f"moved, turn 2: confirmed routing_miss {sum(map(conf, moved2))}/{len(moved2)}": all(map(conf, moved2)),
        f"moved, turn 3: no routing_miss/evicted {sum(not bad(r['cause']) for r in moved3)}/{len(moved3)}":
            not any(bad(r["cause"]) for r in moved3),
        f"stayed, turn 2: no routing_miss/evicted {sum(not bad(r['cause']) for r in stayed2)}/{len(stayed2)}":
            not any(bad(r["cause"]) for r in stayed2),
        f"noheader, turn 2: no confirmed claim {sum(not conf(r) for r in nohdr2)}/{len(nohdr2)}":
            not any(map(conf, nohdr2)),
    }
    for k, v in checks.items():
        print("ok  " if v else "FAIL", k)
    ok = all(checks.values())
    print("PASS" if ok else "FAIL")
    if args.out:
        json.dump({"workers": [A, B], "checks": checks, "rows": rows, "pass": ok}, open(args.out, "w"), indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
