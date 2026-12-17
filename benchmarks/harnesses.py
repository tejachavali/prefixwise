"""How cache-friendly an agent harness's prompts are, from its own logs: a table, one row per trace.

    python benchmarks/harnesses.py                                  # the pinned traces in benchmarks/traces/
    python benchmarks/harnesses.py --trace mine=claude-code:~/.claude/projects --trace cx=codex:~/.codex
    python benchmarks/harnesses.py --out benchmarks/runs/<date>-harnesses.md   # also writes the .json beside it

Each trace is imported with the real `prefixwise import <source>` (a separate process, into a ledger of its
own in a temporary folder), and its rows are scored by `prefixwise check`'s own arithmetic (check.judge,
check.Score), so the table says what `check --json` would say of the same requests:

  hit rate             cached tokens / prompt tokens
  avoidable misses     misses with avoidable tokens / misses (a miss: any cause but `none`)
  score                avoidable tokens / prompt tokens, lower is better. Avoidable tokens are the ledger's:
                       the prefix the previous turn could have served and this one did not read, on a verdict
                       that the miss was waste. An eviction, a routing miss and an expiry never count
                       (check.NOT_COUNTED), nor a legitimate change, nor a miss nothing explains
  unexplained          uncached tokens on `unknown` rows / prompt tokens: what the score cannot see

What a trace can show depends on its format. A gateway's request log holds the prompts, so every cause the
proxy names can be named. Claude Code's and Codex's logs hold usage and what changed, not the prompts, so a
waste their logs do not record (a timestamp in the system prompt) is `unknown` there: a score of 0 with a
large unexplained share says the evidence was thin, not that the prompts were clean.

The pinned traces are synthetic fixtures (benchmarks/traces/build.py) that show each kind of row and test the
import path offline; they say nothing about how the harnesses compare. The table holds no hostname, user name
or absolute path: a trace outside the repository is shown by its folder's name. The same traces and version
give the same bytes.

A public comparison, from a dataset's per-run usage instead of logs (`--dataset`):

    python benchmarks/harnesses.py --dataset finding-the-right-fit            # download, check, cache, compare
    python benchmarks/harnesses.py --dataset finding-the-right-fit --dataset-file task_level.tsv   # a local copy

`finding-the-right-fit`: yixuanli97/finding-the-right-fit on Hugging Face, revision 92ffbd7d (pinned in
DATASETS), from Li et al. 2026, "Finding the Right Fit: Model-Harness Interactions across Agent Tasks", arXiv
preprint arXiv:2610.00917. License: CC BY-NC 4.0 (non-commercial; analysis only, not for training). It holds
one scored run per task of six harnesses with five models on three benchmarks, with each run's total input and
cached tokens. It is downloaded only when --dataset is given (never by default, never by the tests), at the
pinned revision with the standard library; its SHA-256 must be the pinned one (a mismatch stops the run); it is
cached outside the repository and never committed, nor any row or per-task value of it: only the aggregates
computed here. Each run prints the license and asks that you accept its terms. For each model, every harness
the file has for it is compared on the same tasks only: the tasks every one of them ran with usage recorded,
with the runs left out counted by harness, benchmark and why. Then each pair of harnesses on the tasks both
ran, with how many tasks each cached more of. What this can say is narrow and the record says so: per-run
totals, not per model call, so no cause is named and no score is given (no prompts, no turns), only the cached
share; one run per task; the models through OpenRouter; each harness at the version the dataset ran.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import statistics
import subprocess
import sys
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRACES = HERE / "traces"
SOURCES = ("claude-code", "codex", "gateway")
sys.path.insert(0, str(ROOT / "src"))

from prefixwise import __version__, check  # noqa: E402
from prefixwise.ledger import Ledger  # noqa: E402


# ---------------------------------------------------------------- traces

def pinned() -> list[dict]:
    """The traces under benchmarks/traces/: each folder with a trace.json (harness, source, the logs' place in
    the folder, provenance)."""
    out = []
    for manifest in sorted(TRACES.glob("*/trace.json")):
        meta = json.loads(manifest.read_text())
        out.append({**meta, "name": manifest.parent.name, "path": manifest.parent / meta.get("log", ".")})
    return out


def parse_trace(spec: str) -> dict:
    """NAME=SOURCE:PATH (a trace of your own)."""
    name, sep, rest = spec.partition("=")
    source, sep2, path = rest.partition(":")
    if not (sep and sep2 and name and path) or source not in SOURCES:
        raise ValueError(f"--trace {spec!r}: want NAME=SOURCE:PATH, SOURCE one of {', '.join(SOURCES)}")
    return {"name": name, "harness": name, "source": source, "path": Path(os.path.expanduser(path)),
            "provenance": "given with --trace"}


def shown_path(path: Path) -> str:
    """Relative to the repository when inside it; otherwise the folder's name alone (no home directory)."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return Path(path).name


def _log_files(trace: dict) -> list[Path]:
    path = Path(trace["path"])
    if path.is_file():
        return [path]
    pattern = "rollout-*.jsonl" if trace["source"] == "codex" else "*.jsonl"
    return sorted(path.rglob(pattern))


def version_of(trace: dict) -> str:
    """The harness's version as the trace says it (the most common, on a tie the latest in sort order), else -.
    Claude Code writes `version` on its entries; Codex `cli_version` in session_meta; a gateway log, at best,
    the client's User-Agent."""
    seen: Counter = Counter()
    for f in _log_files(trace):
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if not isinstance(e, dict):
                continue
            if trace["source"] == "claude-code" and isinstance(e.get("version"), str):
                seen[e["version"]] += 1
            elif trace["source"] == "codex" and e.get("type") == "session_meta":
                p = e.get("payload") if isinstance(e.get("payload"), dict) else {}
                if isinstance(p.get("cli_version"), str):
                    seen[p["cli_version"]] += 1
            elif trace["source"] == "gateway":
                headers = e.get("request_headers") or e.get("headers")
                if isinstance(headers, dict):
                    ua = next((v for k, v in headers.items() if k.lower() == "user-agent"), None)
                    if isinstance(ua, str):
                        seen[ua] += 1
    if not seen:
        return "-"
    return max(seen.items(), key=lambda kv: (kv[1], kv[0]))[0]


# ---------------------------------------------------------------- one trace

def run_trace(trace: dict, tmp: Path) -> dict:
    """Import one trace with the real CLI into a fresh ledger, then score its rows as check does."""
    ledger = tmp / f"{trace['name']}.db"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    for k in [k for k in env if k.startswith("PREFIXWISE_")]:
        env.pop(k)  # a deployment's settings (prices, a collector, a key) do not reach the import
    proc = subprocess.run([sys.executable, "-m", "prefixwise", "import", trace["source"], "--path", str(trace["path"]),
                           "--ledger", str(ledger), "--json"], capture_output=True, text=True, env=env, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"prefixwise import {trace['source']} failed on {trace['name']}: "
                           f"{(proc.stderr or proc.stdout).strip()}")
    stats = json.loads(proc.stdout)
    led = Ledger(str(ledger))
    try:
        rows = check.rows_since(led, 0)
    finally:
        led.close()
    rep = check.judge(rows, fail_on=(), mock=False, allow_empty=True)
    sc = rep.score
    counted = sorted({r.cause for r in sc.requests_scored if r.avoidable_tokens})
    return {"name": trace["name"], "harness": trace["harness"], "source": trace["source"],
            "version": version_of(trace), "trace": shown_path(trace["path"]),
            "provenance": trace.get("provenance"), "imported": stats.get("imported", 0),
            "sessions": rep.scenarios, "score": sc.to_dict(), "counted_causes": counted}


# ---------------------------------------------------------------- the table

def _pct(x) -> str:
    return "-" if x is None else f"{x:.1%}"


def _tokens(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


def top_causes(result: dict) -> str:
    counted, excused = set(result["counted_causes"]), set(result["score"]["not_counted"])
    parts = []
    for c in result["score"]["top_causes"]:
        mark = " (counted)" if c["cause"] in counted else " (not counted)" if c["cause"] in excused else ""
        parts.append(f"`{c['cause']}` {_tokens(c['uncached_tokens'])}{mark}")
    return ", ".join(parts) or "-"


def render(results: list[dict]) -> str:
    lines = [
        "# Cache-friendliness by agent harness",
        "",
        f"`python benchmarks/harnesses.py`, Prefixwise {__version__}. Each trace imported with `prefixwise import`, "
        "its rows scored by `prefixwise check`'s arithmetic. **A tool, not a ranking:** read each row against its "
        "trace's provenance.",
        "",
        "| harness | version (from the trace) | trace | requests | hit rate | avoidable misses | score | "
        "unexplained | top causes (uncached tokens) |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        s = r["score"]
        miss = f"{s['avoidable_misses']} of {s['misses']}" if s["misses"] else "-"
        lines.append(f"| {r['harness']} | {r['version']} | `{r['trace']}` | {s['requests']} | {_pct(s['hit_rate'])} "
                     f"| {miss} | {_pct(s['avoidable_share'])} | {_pct(s['unexplained_share'])} | {top_causes(r)} |")
    lines += [
        "",
        "- **score:** avoidable tokens / prompt tokens, lower is better (`score.avoidable_share` in "
        "`prefixwise check --json`). Never counted: " + ", ".join(f"`{c}`" for c in sorted(check.NOT_COUNTED))
        + ", a legitimate change (first write, model switch, new tools, compaction), and a miss nothing explains.",
        "- **unexplained:** uncached tokens of `unknown` misses / prompt tokens. Claude Code's and Codex's logs "
        "hold no prompts, so a waste they do not record shows here, not in the score.",
        "- **avoidable misses:** misses with avoidable tokens, of all misses (any cause but `none`).",
        "",
        "Provenance:",
        "",
    ]
    for r in results:
        lines.append(f"- `{r['trace']}`: {r['provenance']}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- a public dataset

# Pinned: the revision, and the SHA-256 of the file that revision served on 2026-12-17. A dataset is added here
# with all of these; another revision of a known one is accepted only with --sha256 (the hash it should have).
DATASETS = {
    "finding-the-right-fit": {
        "repo": "yixuanli97/finding-the-right-fit",
        "revision": "92ffbd7daf5ce7bc4b1e996e962a46ca52876820",
        "file": "results/task_level.tsv",
        "sha256": "83e9ad5c50cd71cd517bfe975ef8030babee49bfdadeba48eeee0952d1ca0b0d",
        "license": "CC BY-NC 4.0 (non-commercial; analysis only, not for training)",
        "citation": "Li, Zhou, Teng, Yang, Deng, Lyu, Dong, Chen, An. Finding the Right Fit: Model-Harness "
                    "Interactions across Agent Tasks. arXiv preprint arXiv:2610.00917, 2026 "
                    "(https://arxiv.org/abs/2610.00917)",
        "columns": ("harness", "benchmark", "model", "task_id", "reward", "reward_status", "model_calls",
                    "input_tokens", "cached_tokens", "output_tokens", "agent_seconds", "cost_usd",
                    "trajectory_available"),
        # The file names harnesses only; their versions are the dataset card's.
        "versions": {"Claude Code": "2.1.251", "Codex": "0.150.1", "OpenHands": "Software Agent SDK 1.44.1",
                     "DSH": "DeepSeek Harness 0.1.1-rc.2", "PI": "0.84.4", "openJiuwen": "0.1.18"},
        "about": "one scored run per task; models through OpenRouter, pinned to first-party providers; usage is "
                 "each run's total (input including cached), not per model call; Claude Code and PI logs carry "
                 "no system prompt",
    },
}


def parse_dataset(spec: str) -> tuple[str, str]:
    """NAME[@REVISION] -> (name, revision); the pinned revision when none is given."""
    name, _, revision = spec.partition("@")
    if name not in DATASETS:
        raise ValueError(f"--dataset {spec!r}: known datasets: {', '.join(sorted(DATASETS))}")
    return name, revision or DATASETS[name]["revision"]


def dataset_url(name: str, revision: str) -> str:
    d = DATASETS[name]
    return f"https://huggingface.co/datasets/{d['repo']}/resolve/{revision}/{d['file']}"


def default_cache() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "prefixwise-benchmarks"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_sha(name: str, revision: str, sha256: str | None) -> str:
    if sha256:
        return sha256.lower()
    if revision != DATASETS[name]["revision"]:
        raise ValueError(f"{name}@{revision} is not the pinned revision ({DATASETS[name]['revision']}): give the "
                         "SHA-256 its file should have with --sha256")
    return DATASETS[name]["sha256"]


def check_file(path: Path, want: str) -> str:
    got = _sha256(path)
    if got != want:
        raise ValueError(f"{path.name}: SHA-256 {got}, expected {want}. The file is not the pinned one: "
                         "nothing was compared")
    return got


def fetch(name: str, revision: str, cache: Path, sha256: str | None = None, urlopen=urllib.request.urlopen) -> Path:
    """The dataset's file at the revision, from the cache or downloaded into it, checked against its SHA-256.
    The cache must be outside the repository: the dataset (CC BY-NC 4.0) is never committed to an MIT one."""
    want = expected_sha(name, revision, sha256)
    cache = Path(cache).expanduser().resolve()
    if cache == ROOT or ROOT in cache.parents:
        raise ValueError("the cache must be outside the repository (the dataset is never committed): --cache DIR")
    path = cache / name / revision / Path(DATASETS[name]["file"]).name
    if path.is_file() and _sha256(path) == want:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    req = urllib.request.Request(dataset_url(name, revision), headers={"User-Agent": "prefixwise-benchmarks"})
    with urlopen(req, timeout=120) as resp, open(part, "wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    try:
        check_file(part, want)
    except ValueError:
        part.unlink(missing_ok=True)
        raise
    part.replace(path)
    return path


def _count(cell: str) -> int | None:
    try:
        n = int(cell)
    except (TypeError, ValueError):
        return None
    return n if n >= 0 else None


def read_runs(path: Path, columns: tuple) -> tuple[dict, list]:
    """(runs, dropped). runs: (model, harness, benchmark, task_id) -> {input, cached, cost}; dropped: (model,
    harness, benchmark, task_id, why) for each run whose usage cannot be used. The header must be the expected
    columns, or nothing is read."""
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if tuple(reader.fieldnames or ()) != tuple(columns):
            raise ValueError(f"{Path(path).name}: columns {reader.fieldnames}, expected {list(columns)}")
        runs, dropped = {}, []
        for r in reader:
            key = (r["model"], r["harness"], r["benchmark"], r["task_id"])
            inp, cached = _count(r["input_tokens"]), _count(r["cached_tokens"])
            why = ("no usage (empty cells)" if inp is None or cached is None else
                   "no usage (0 input tokens)" if inp == 0 else
                   "cached tokens above input tokens" if cached > inp else
                   "a second run of the task" if key in runs else None)
            if why:
                dropped.append((*key, why))
                continue
            try:
                cost = float(r["cost_usd"]) if r["cost_usd"] not in ("", None) else None
            except ValueError:
                cost = None
            runs[key] = {"input": inp, "cached": cached, "cost": cost}
    return runs, dropped


def _summary(rs: list[dict], benchmarks: list[str] | None = None, keys: list | None = None) -> dict:
    inp, cached = sum(r["input"] for r in rs), sum(r["cached"] for r in rs)
    priced = [r["cost"] for r in rs if r["cost"] is not None]
    out = {"runs": len(rs), "input_tokens": inp, "cached_tokens": cached, "uncached_tokens": inp - cached,
           "cached_share": round(cached / inp, 6) if inp else None,
           "median_run_cached_share": round(statistics.median(r["cached"] / r["input"] for r in rs), 6) if rs else None,
           "cost_usd": round(sum(priced), 4) if priced else None, "priced_runs": len(priced)}
    if benchmarks is not None:
        out["by_benchmark"] = {}
        for b in benchmarks:
            sub = [r for r, k in zip(rs, keys) if k[0] == b]
            i, c = sum(r["input"] for r in sub), sum(r["cached"] for r in sub)
            out["by_benchmark"][b] = {"runs": len(sub), "cached_share": round(c / i, 6) if i else None}
    return out


def compare(runs: dict, dropped: list) -> list[dict]:
    """Per model: every harness on the tasks all of them ran with usage (the intersection), the tasks left out and
    why, and each pair of harnesses on the tasks both ran, with how many tasks each cached the larger share of."""
    why = {(m, h, b, t): w for m, h, b, t, w in dropped}
    out = []
    for model in sorted({k[0] for k in runs} | {d[0] for d in dropped}):
        harnesses = sorted({k[1] for k in runs if k[0] == model} | {d[1] for d in dropped if d[0] == model})
        tasks = {h: {(k[2], k[3]) for k in runs if k[0] == model and k[1] == h} for h in harnesses}
        every = sorted(set().union(*tasks.values()) | {(d[2], d[3]) for d in dropped if d[0] == model})
        common = sorted(set.intersection(*tasks.values())) if tasks else []
        # The tasks left out, counted by harness, benchmark and why: no task's own id or values leave this
        # function (the dataset's terms: only aggregates computed here are kept or committed).
        missing: Counter = Counter()
        for task in every:
            if task not in common:
                missing.update((h, task[0], why.get((model, h, *task), "no run"))
                               for h in harnesses if task not in tasks[h])
        left_out = {"tasks": len(every) - len(common),
                    "runs": [{"harness": h, "benchmark": b, "why": w, "count": n}
                             for (h, b, w), n in sorted(missing.items())]}
        benchmarks = sorted({b for b, _ in common})
        rows = {h: _summary([runs[(model, h, *t)] for t in common], benchmarks, common) for h in harnesses}
        pairs = []
        for a, b in itertools.combinations(harnesses, 2):
            both = sorted(tasks[a] & tasks[b])
            ra, rb = [runs[(model, a, *t)] for t in both], [runs[(model, b, *t)] for t in both]
            share = lambda r: r["cached"] / r["input"]  # noqa: E731
            pairs.append({"a": a, "b": b, "tasks": len(both), "a_summary": _summary(ra), "b_summary": _summary(rb),
                          "a_more": sum(share(x) > share(y) for x, y in zip(ra, rb)),
                          "b_more": sum(share(x) < share(y) for x, y in zip(ra, rb)),
                          "ties": sum(share(x) == share(y) for x, y in zip(ra, rb))})
        out.append({"model": model, "harnesses": harnesses, "tasks": len(every), "common_tasks": len(common),
                    "benchmarks": benchmarks, "by_harness": rows, "left_out": left_out, "pairs": pairs})
    return out


def _m(n: int) -> str:
    return f"{n / 1e6:,.1f}M"


def _cost(s: dict) -> str:
    if s["cost_usd"] is None:
        return "-"
    # (A total over fewer runs is not comparable with the others' totals: it says so.)
    tail = "" if s["priced_runs"] == s["runs"] else f" ({s['priced_runs']} of {s['runs']} runs priced: not comparable)"
    return f"${s['cost_usd']:,.2f}{tail}"


def render_dataset(name: str, revision: str, sha: str, models: list[dict]) -> str:
    d = DATASETS[name]
    versions = d.get("versions", {})
    lines = [
        f"# Cached share by agent harness: {name}",
        "",
        f"`python benchmarks/harnesses.py --dataset {name}`, Prefixwise {__version__}.",
        "",
        f"- **Dataset:** [{d['repo']}](https://huggingface.co/datasets/{d['repo']}), revision `{revision}`, "
        f"`{d['file']}`, SHA-256 `{sha}`",
        f"- **License:** {d['license']}. The file is not in this repository; this record holds aggregates only.",
        f"- **Citation:** {d['citation']}",
        f"- **What the data is:** {d['about']}.",
        "",
        "**What this can and cannot say.** The file has each run's total input and cached tokens, not each model "
        "call's, and no prompts, so Prefixwise names no cause and gives no score here: only how much of each "
        "harness's input the provider served from its cache, on the same tasks with the same model. One run per "
        "task, so run-to-run spread is not measured; the models were called through OpenRouter, whose routing can "
        "itself cost cache hits; each harness is at the one version the dataset ran. Read a difference as what "
        "these runs showed, not as a ranking of the harnesses. openJiuwen cached 97% or more with every model: "
        "worth checking against how it counts cached tokens before reading that as a result.",
        "",
        "Cached share: cached / input tokens, pooled over the runs (a long run weighs more), and the median of the "
        "runs' own shares. Uncached: input less cached tokens. Cost: the dataset's, at OpenRouter prices.",
    ]
    for m in models:
        lines += ["", f"## {m['model']}", "",
                  f"{len(m['harnesses'])} harnesses, compared on the {m['common_tasks']} of {m['tasks']} tasks every "
                  "one of them ran with usage recorded.", ""]
        bench = m["benchmarks"]
        lines.append("| harness | version (dataset card) | runs | cached share | median run | uncached | cost | "
                     + " | ".join(bench) + " |")
        lines.append("|---|---|---:|---:|---:|---:|---:|" + "---:|" * len(bench))
        for h in m["harnesses"]:  # (by name, not by share: a table to read, not a leaderboard)
            s = m["by_harness"][h]
            per = " | ".join(_pct(s["by_benchmark"][b]["cached_share"]) for b in bench)
            lines.append(f"| {h} | {versions.get(h, '-')} | {s['runs']} | {_pct(s['cached_share'])} | "
                         f"{_pct(s['median_run_cached_share'])} | {_m(s['uncached_tokens'])} | {_cost(s)} | {per} |")
        if len(m["pairs"]):
            lines += ["", "Each pair on the tasks both ran (more tasks than above when a third harness lacks some):", "",
                      "| pair | tasks | cached share | median run | uncached | tasks each cached more of (ties) |",
                      "|---|---:|---:|---:|---:|---|"]
            for p in m["pairs"]:
                a, b = p["a_summary"], p["b_summary"]
                lines.append(f"| {p['a']} / {p['b']} | {p['tasks']} | {_pct(a['cached_share'])} / "
                             f"{_pct(b['cached_share'])} | {_pct(a['median_run_cached_share'])} / "
                             f"{_pct(b['median_run_cached_share'])} | {_m(a['uncached_tokens'])} / "
                             f"{_m(b['uncached_tokens'])} | {p['a_more']} / {p['b_more']} ({p['ties']}) |")
        if m["left_out"]["tasks"]:
            runs_out = m["left_out"]["runs"]
            lines += ["", f"Left out of the comparison above: {m['left_out']['tasks']} tasks, for "
                      f"{sum(x['count'] for x in runs_out)} runs without usable usage (by harness and benchmark):"]
            for x in runs_out:
                lines.append(f"- {x['harness']}, {x['benchmark']}: {x['count']} ({x['why']})")
    return "\n".join(lines) + "\n"


def notice(name: str) -> str:
    d = DATASETS[name]
    return (f"harnesses: {d['repo']} is {d['license']}: for non-commercial analysis, not for training, "
            f"fine-tuning or distilling models. Running --dataset {name} means you accept its terms "
            f"(https://huggingface.co/datasets/{d['repo']}). Cite: {d['citation']}.")


def run_dataset(spec: str, cache: Path, local: str | None, sha256: str | None) -> tuple[str, dict]:
    name, revision = parse_dataset(spec)
    print(notice(name), file=sys.stderr)  # (stderr: stdout is the table)
    if local:
        path = Path(local).expanduser()
        sha = check_file(path, expected_sha(name, revision, sha256))
    else:
        path = fetch(name, revision, cache, sha256)
        sha = _sha256(path)
    runs, dropped = read_runs(path, DATASETS[name]["columns"])
    models = compare(runs, dropped)
    doc = {"version": 1, "prefixwise": __version__, "dataset": name, "repo": DATASETS[name]["repo"],
           "revision": revision, "file": DATASETS[name]["file"], "sha256": sha, "license": DATASETS[name]["license"],
           "citation": DATASETS[name]["citation"], "runs_used": len(runs), "runs_dropped": len(dropped),
           "models": models}
    return render_dataset(name, revision, sha, models), doc


def main(argv: list[str] | None = None) -> int:
    fit = DATASETS["finding-the-right-fit"]
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"--dataset finding-the-right-fit: {fit['repo']} on Hugging Face, revision {fit['revision']}, "
               f"{fit['license']}.\nCite: {fit['citation']}.\nDownloaded only when --dataset is given; never "
               "committed. Prefixwise computes aggregates of it only.")
    ap.add_argument("--trace", action="append", default=[], metavar="NAME=SOURCE:PATH",
                    help="a trace of your own (instead of the pinned ones): SOURCE is claude-code, codex or gateway")
    ap.add_argument("--dataset", metavar="NAME[@REVISION]",
                    help=f"compare harnesses on a public dataset instead: {', '.join(sorted(DATASETS))}")
    ap.add_argument("--dataset-file", metavar="FILE", help="--dataset: a local copy of its file (checked the same way)")
    ap.add_argument("--sha256", metavar="HEX", help="--dataset: the SHA-256 to expect (needed for another revision)")
    ap.add_argument("--cache", metavar="DIR", default=None,
                    help="--dataset: where the download is kept (default ~/.cache/prefixwise-benchmarks; never the repo)")
    ap.add_argument("--out", metavar="FILE.md", help="also write the table here, and the results as JSON beside it")
    ap.add_argument("--json", action="store_true", help="print the results as JSON instead of the table")
    args = ap.parse_args(argv)
    if args.dataset:
        try:
            table, doc = run_dataset(args.dataset, Path(args.cache) if args.cache else default_cache(),
                                     args.dataset_file, args.sha256)
        except (ValueError, OSError) as exc:  # (urllib's errors are OSErrors)
            print(f"harnesses: {exc}", file=sys.stderr)
            return 1
        return _emit(table, doc, args)
    try:
        traces = [parse_trace(t) for t in args.trace] or pinned()
    except ValueError as exc:
        print(f"harnesses: {exc}", file=sys.stderr)
        return 2
    if not traces:
        print(f"harnesses: no traces (none under {shown_path(TRACES)}, and no --trace)", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="prefixwise-harnesses-") as tmp:
        try:
            results = [run_trace(t, Path(tmp)) for t in traces]
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"harnesses: {exc}", file=sys.stderr)
            return 1
    return _emit(render(results), {"version": 1, "prefixwise": __version__, "results": results}, args)


def _emit(table: str, doc: dict, args) -> int:
    if args.out:
        out = Path(args.out)
        out.write_text(table)
        out.with_suffix(".json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(json.dumps(doc, indent=2, sort_keys=True) if args.json else table, end="" if not args.json else "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
