"""Summarize the stage-1 GPU runs and check them against the blog's numbers.

    python gpu_summary.py RESULTS_DIR   # writes RESULTS_DIR/summary.json

Per run directory: window.json (epoch window + runtime), smi.csv
(nvidia-smi at 1 s), and the run's own records. GPU busy seconds = sum of
utilization.gpu x sample interval inside the timed window. nvidia-smi's
utilization is the share of the sample period with a kernel running, the
same "busy" definition as the blog's CUPTI measure, but sampled at 1 s.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

# Blog, 2026-12-14 (Figures 1, 2, 5). util = GPU busy / runtime.
EXPECTED = {
    "stock_vllm": {"runtime_s": 587.3, "util": 0.36, "idle_s": 377},
    "quail": {"runtime_s": 107.1, "util": 0.99, "idle_s": 0.7},
    "replay_pack1": {"runtime_s": 567.6, "util": 0.37, "idle_s": 355},
    "replay_pack8": {"runtime_s": 268.7, "util": 0.87, "idle_s": 35},
}
RUNTIME_TOL = 0.15   # +-15% of their runtime
UTIL_TOL = 0.10      # +-10 percentage points of their utilization
JOIN_REQUESTS = 248_198
MEAN_TOKENS, MEAN_TOKENS_TOL = 3_965, 0.02
KV_TOKENS, KV_TOL = 480_000, 0.05


def parse_smi(text):
    rows = []
    for line in text.splitlines()[1:]:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4 or not parts[1].endswith("%"):
            continue
        rows.append({
            "t": datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp(),
            "util": float(parts[1].split()[0]),
            "power_w": float(parts[2].split()[0]),
            "mem_mib": float(parts[3].split()[0])})
    return rows


def busy_seconds(samples, start, end):
    """nvidia-smi's utilization describes the period before each sample."""
    busy = 0.0
    for a, b in zip(samples, samples[1:]):
        lo, hi = max(a["t"], start), min(b["t"], end)
        if hi > lo:
            busy += b["util"] / 100 * (hi - lo)
    return round(busy, 2)


def verdict(got, exp):
    rt = abs(got["runtime_s"] - exp["runtime_s"]) <= RUNTIME_TOL * exp["runtime_s"]
    ut = abs(got["util"] - exp["util"]) <= UTIL_TOL
    return {"runtime_ok": rt, "util_ok": ut, "pass": rt and ut}


def summarize(run):
    window = json.loads((run / "window.json").read_text())
    samples = parse_smi((run / "smi.csv").read_text())
    end = window["call_end"]
    start = end - window["runtime_s"]   # the reported runtime ends at the answer
    busy = busy_seconds(samples, start, end)
    inside = [s for s in samples if start <= s["t"] < end] or [{"power_w": 0, "mem_mib": 0}]
    got = {"runtime_s": round(window["runtime_s"], 2), "gpu_busy_s": busy,
           "gpu_idle_s": round(window["runtime_s"] - busy, 2),
           "util": round(busy / window["runtime_s"], 3),
           "mean_power_w": round(sum(s["power_w"] for s in inside) / len(inside), 1),
           "peak_mem_mib": max(s["mem_mib"] for s in inside)}
    quailb = run / "quailb" / "run.json"
    if quailb.exists():  # Quail's own memory report; vLLM runs also have vllm_capacity.json
        queries = json.loads(quailb.read_text()).get("queries") or [{}]
        measured = queries[0].get("measurements") or {}
        got["quail_memory_capacity"] = measured.get("memory_capacity")
    for name in ("vllm_capacity.json", "replay.json"):
        if (run / name).exists():
            record = json.loads((run / name).read_text())
            got["kv_cache_tokens"] = (record.get("capacity", record)).get("kv_cache_size_tokens")
            if name == "replay.json":
                got.update({k: record[k] for k in ("requests", "prompt_tokens",
                                                   "cached_tokens", "agreement_with_stock")})
    return got


def request_checks(pkl):
    import pickle
    calls = pickle.loads(pkl.read_bytes())
    joins = [c for c in calls if c["kind"] == "join"]
    n = sum(len(c["pairs"]) for c in joins)
    tokens = sum(c["prompt_tokens"] for c in joins)
    mean = tokens / max(1, n)
    return {"order": [c["kind"] for c in calls], "join_requests": n,
            "join_requests_ok": n == JOIN_REQUESTS,
            "per_join": [{"pairs": len(c["pairs"]), "anchors": len(c["prefix_texts"]),
                          "partners": len(c["suffix_texts"]), "submission": c["submission"],
                          "prompt_tokens": c["prompt_tokens"], "cached_tokens": c["cached_tokens"],
                          "wall_s": round(c["wall_s"], 2)} for c in joins],
            "filters": [{"stages": c["stages"], "wall_s": round(c["wall_s"], 2)}
                        for c in calls if c["kind"] == "filter"],
            "mean_join_tokens": round(mean, 1),
            "mean_join_tokens_ok": abs(mean - MEAN_TOKENS) <= MEAN_TOKENS_TOL * MEAN_TOKENS}


def main(results):
    results = Path(results)
    out = {}
    for name, exp in EXPECTED.items():
        if not (results / name / "window.json").exists():
            out[name] = {"missing": True}
            continue
        got = summarize(results / name)
        got["expected"] = exp
        got.update(verdict(got, exp))
        if got.get("kv_cache_tokens"):
            got["kv_ok"] = abs(got["kv_cache_tokens"] - KV_TOKENS) <= KV_TOL * KV_TOKENS
        out[name] = got
    pkl = results / "stock_vllm" / "requests.pkl"
    if pkl.exists():
        out["stock_vllm_requests"] = request_checks(pkl)
    (results / "summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
