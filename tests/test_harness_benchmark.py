"""The cache-friendliness score (prefixwise.check.Score) and the harness benchmark (benchmarks/harnesses.py).

The score's rows are the ledger's columns as `check.rows_since` reads them (check.ROW_COLUMNS), with the
token counts the importers and the proxy write; the benchmark runs on the pinned fixture traces
(benchmarks/traces/build.py), which hold no real content.
"""

import importlib.util
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from prefixwise import check
from prefixwise.importers import import_codex
from prefixwise.ledger import Ledger, LedgerEntry

ROOT = Path(__file__).resolve().parents[1]
SRC = str(ROOT / "src")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def row(cause, prompt, cached, avoidable=0, session="s1", model="claude-opus-5-5", status=200):
    """One ledger row as check.rows_since returns it."""
    r = dict.fromkeys(check.ROW_COLUMNS)
    r.update(session_id=session, model=model, provider="anthropic", cause=cause, status=status,
             prompt_tokens=prompt, cached_tokens=cached, avoidable_tokens=avoidable)
    return r


# -- the score's arithmetic ------------------------------------------------------------------

def test_the_score_is_avoidable_over_prompt_tokens_per_request_and_for_the_run():
    rows = [row("first_write", 20000, 0),
            row("none", 20500, 20000),
            row("tool_reserialize", 21000, 0, avoidable=20500),  # waste: the previous prompt, unread
            row("none", 21500, 21000)]
    rep = check.judge(rows, check.DEFAULT_FAIL_ON)
    sc = rep.score
    assert (sc.requests, sc.prompt_tokens, sc.cached_tokens, sc.avoidable_tokens) == (4, 83000, 41000, 20500)
    assert sc.avoidable_share == round(20500 / 83000, 6) and sc.hit_rate == round(41000 / 83000, 6)
    assert (sc.misses, sc.avoidable_misses, sc.avoidable_miss_share) == (2, 1, 0.5)  # first_write is a miss too
    assert [(r.turn, r.cause, r.score) for r in sc.requests_scored] == [
        (1, "first_write", 0.0), (2, "none", 0.0), (3, "tool_reserialize", round(20500 / 21000, 6)), (4, "none", 0.0)]
    assert sc.top_causes() == [("tool_reserialize", 21000), ("first_write", 20000)]
    # the gate is unchanged by it: the finding carries the same tokens
    assert len(rep.findings) == 1 and rep.findings[0].reusable_tokens == 20500


def test_evictions_and_expected_causes_never_count_against_the_prompts():
    # The ledger writes no avoidable tokens on these (legit is not False); a row that says otherwise (a later
    # rule, another edge) is still kept out by name for the serving side's causes.
    rows = [row("first_write", 10000, 0),
            row("evicted", 10500, 0, avoidable=10000),
            row("routing_miss", 11000, 0, avoidable=10500),
            row("ttl_expired", 11500, 0, avoidable=11000),
            row("model_switch", 12000, 0),
            row("compaction_rewrite", 5000, 0),
            row("unknown", 5500, 0)]
    sc = check.judge(rows, check.DEFAULT_FAIL_ON).score
    assert sc.avoidable_tokens == 0 and sc.avoidable_share == 0.0 and sc.avoidable_misses == 0
    assert all(r.avoidable_tokens == 0 and r.score == 0.0 for r in sc.requests_scored)
    assert sc.not_counted_tokens == {"evicted": 10500, "routing_miss": 11000, "ttl_expired": 11500}
    # a miss nothing explains is neither counted nor excused: it is shown apart
    assert sc.unexplained_tokens == 5500 and sc.unexplained_share == round(5500 / 65500, 6)


def test_failed_requests_and_empty_prompts_are_not_scored():
    rows = [row("first_write", 3000, 0), row(None, 0, 0, status=500), row("none", 0, 0)]
    sc = check.judge(rows, check.DEFAULT_FAIL_ON).score
    assert sc.requests == 2 and [r.turn for r in sc.requests_scored] == [1, 3]  # turn numbers count the failure
    assert sc.requests_scored[1].score is None  # no prompt tokens: no score, not a perfect one
    empty = check.judge([], check.DEFAULT_FAIL_ON, allow_empty=True).score
    assert empty.avoidable_share is None and empty.hit_rate is None and empty.avoidable_miss_share is None


def test_the_score_in_the_json_report_and_on_the_verdict_line():
    rows = [row("first_write", 4000, 0), row("volatile_system", 4200, 0, avoidable=4000), row("none", 4400, 4200)]
    rep = check.judge(rows, ("tool_reserialize",))  # not gated: still scored
    d = rep.to_dict()
    assert d["score"] == {"avoidable_share": round(4000 / 12600, 6), "hit_rate": round(4200 / 12600, 6),
                          "avoidable_miss_share": 0.5, "unexplained_share": 0.0, "requests": 3,
                          "prompt_tokens": 12600, "cached_tokens": 4200, "avoidable_tokens": 4000, "misses": 2,
                          "avoidable_misses": 1, "unexplained_tokens": 0,
                          "not_counted": ["evicted", "routing_miss", "ttl_expired"], "not_counted_tokens": {},
                          "top_causes": [{"cause": "volatile_system", "uncached_tokens": 4200},
                                         {"cause": "first_write", "uncached_tokens": 4000}]}
    assert d["request_scores"][1] == {"scenario": "s1", "turn": 2, "model": "claude-opus-5-5",
                                      "cause": "volatile_system", "prompt_tokens": 4200, "cached_tokens": 0,
                                      "avoidable_tokens": 4000, "score": round(4000 / 4200, 6)}
    json.dumps(d)  # plain JSON
    last = check.render(rep).splitlines()[-1]
    assert last.startswith("PASS: 0 findings") and "Score: 31.7% of prompt tokens avoidable (4,000 of 12,600; " \
                                                     "1 of 2 misses), hit rate 33.3%" in last


def test_the_score_from_a_real_ledger_and_an_import(tmp_path):
    # Rows as the ledger stores them, read back the way check reads them.
    led = Ledger(str(tmp_path / "x.db"))
    for i, (cause, prompt, cached, avoidable) in enumerate([("first_write", 9000, 0, 0), ("none", 9400, 9000, 0),
                                                            ("history_edit", 9800, 2000, 7400)]):
        led.record(LedgerEntry(session_id="a", agent_id="main", provider="openai", model="gpt-5.6", cause=cause,
                               prompt_tokens=prompt, cached_tokens=cached, avoidable_tokens=avoidable,
                               avoidable_cost=None, legit=False if avoidable else None), at=1_700_000_000 + i)
    led.flush()
    sc = check.judge(check.rows_since(led, 0), check.DEFAULT_FAIL_ON).score
    assert (sc.prompt_tokens, sc.cached_tokens, sc.avoidable_tokens) == (28200, 11000, 7400)
    # A Codex log with its tools reordered: the importer's avoidable tokens are the score's.
    bench = _load("trace_build", ROOT / "benchmarks" / "traces" / "build.py")
    for rel, text in bench.codex().items():
        (tmp_path / "codex" / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "codex" / rel).write_text(text)
    led2 = Ledger()
    import_codex(tmp_path / "codex", led2)
    sc = check.judge(check.rows_since(led2, 0), ()).score
    reordered = [r for r in sc.requests_scored if r.cause == "tool_reserialize"]
    assert len(reordered) == 1 and reordered[0].avoidable_tokens == 12500  # min(12500, 13000) - 0 read
    assert sc.avoidable_tokens == 12500 and sc.prompt_tokens == 63400


def test_check_bodies_json_carries_the_score():
    env = {**os.environ, "PYTHONPATH": SRC}
    r = subprocess.run([sys.executable, "-m", "prefixwise", "check", "--json", "--bodies",
                        str(ROOT / "examples" / "session.jsonl")], capture_output=True, text=True, env=env, timeout=60)
    d = json.loads(r.stdout)
    assert d["score"]["requests"] == d["summary"]["requests"] == len(d["request_scores"]) == 4
    got = [(x["turn"], x["cause"], x["prompt_tokens"], x["cached_tokens"]) for x in d["request_scores"]]
    assert got == [(1, "first_write", 4200, 0), (2, "none", 4350, 4096), (3, "tool_result_mutation", 4400, 1024),
                   (4, "tool_reserialize", 4400, 0)]
    # The score's avoidable tokens are the rows' (the gate's findings carry the same), however --bodies counts them.
    wasted = [x["avoidable_tokens"] for x in d["request_scores"] if x["avoidable_tokens"]]
    assert wasted == [f["reusable_tokens"] for f in d["findings"]] and len(wasted) == 2
    assert d["score"]["avoidable_tokens"] == sum(wasted) and d["score"]["prompt_tokens"] == 17350


# -- the benchmark ---------------------------------------------------------------------------

def test_the_pinned_traces_are_what_build_py_writes():
    bench = _load("trace_build", ROOT / "benchmarks" / "traces" / "build.py")
    for rel, text in bench.files().items():
        path = ROOT / "benchmarks" / "traces" / rel
        assert path.read_text() == text, f"{rel} differs: run python benchmarks/traces/build.py"


def test_the_benchmark_prints_the_table_for_the_pinned_traces(tmp_path):
    out = tmp_path / "run.md"
    r = subprocess.run([sys.executable, str(ROOT / "benchmarks" / "harnesses.py"), "--out", str(out)],
                       capture_output=True, text=True, timeout=300, env={**os.environ, "PYTHONPATH": SRC})
    assert r.returncode == 0, r.stderr
    table = r.stdout
    assert table == out.read_text()
    assert "| harness | version (from the trace) | trace | requests | hit rate | avoidable misses | score |" in table
    lines = {ln.split(" | ")[0].lstrip("| "): ln for ln in table.splitlines() if ln.startswith("| ") and "fixture" in ln}
    assert set(lines) == {"Claude Code", "Codex", "any harness, through a gateway"}
    # Claude Code's log holds no prompts: nothing proven avoidable, the expiry kept out, the unexplained shown
    assert "| 8 | 55.1% | 0 of 4 | 0.0% | 5.1% |" in lines["Claude Code"]
    assert "`ttl_expired` 21.1k (not counted)" in lines["Claude Code"]
    assert "| 6 | 48.1% | 1 of 3 | 19.7% | 0.0% | `tool_reserialize` 13.0k (counted)" in lines["Codex"]
    assert "`volatile_system` 3.4k (counted)" in lines["any harness, through a gateway"]
    assert "0.0.0-fixture" in lines["Codex"] and "fixture-agent/0.0.0-fixture" in lines["any harness, through a gateway"]
    assert "A tool, not a ranking" in table
    doc = json.loads(out.with_suffix(".json").read_text())
    assert [x["name"] for x in doc["results"]] == ["claude-code-fixture", "codex-fixture", "gateway-fixture"]
    # reproducible, and nothing of the machine it ran on
    again = subprocess.run([sys.executable, str(ROOT / "benchmarks" / "harnesses.py")], capture_output=True,
                           text=True, timeout=300, env={**os.environ, "PYTHONPATH": SRC})
    assert again.stdout == table
    blob = table + out.with_suffix(".json").read_text()
    for private in {socket.gethostname(), str(Path.home()), str(ROOT), os.environ.get("USER") or "\0"} - {""}:
        assert private not in blob


def test_the_benchmark_on_a_trace_of_your_own(tmp_path):
    bench = _load("trace_build", ROOT / "benchmarks" / "traces" / "build.py")
    logs = tmp_path / "my-logs"
    for rel, text in bench.claude_code().items():  # (my-logs stands for ~/.claude/projects)
        path = logs / Path(rel).relative_to("projects")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    harness = _load("harnesses", ROOT / "benchmarks" / "harnesses.py")
    trace = harness.parse_trace(f"mine=claude-code:{logs}")
    result = harness.run_trace(trace, tmp_path)
    assert result["trace"] == "my-logs"  # outside the repository: the folder's name, no home directory
    assert result["version"] == "0.0.0-fixture" and result["score"]["requests"] == 8
    assert "| mine | 0.0.0-fixture | `my-logs` | 8 |" in harness.render([result])
    with pytest.raises(ValueError, match="NAME=SOURCE:PATH"):
        harness.parse_trace("mine=opencode:/x")


# -- a public dataset (--dataset), without the network -------------------------------------------

COLUMNS = ("harness", "benchmark", "model", "task_id", "reward", "reward_status", "model_calls", "input_tokens",
           "cached_tokens", "output_tokens", "agent_seconds", "cost_usd", "trajectory_available")


def tsv(path: Path, runs) -> Path:
    """A small file in finding-the-right-fit's columns: (harness, benchmark, model, task, input, cached, cost)."""
    lines = ["\t".join(COLUMNS)]
    for h, b, m, t, inp, cached, cost in runs:
        lines.append("\t".join([h, b, m, t, "1.0", "verified", "3", str(inp), str(cached), "10", "1.5", str(cost),
                                "True"]))
    path.write_text("\n".join(lines) + "\n")
    return path


RUNS = [  # model M: harnesses A, B, C on tasks t1..t4 of bench X and u1 of bench Y
    ("A", "X", "M", "t1", 1000, 900, 0.5), ("B", "X", "M", "t1", 1000, 500, 0.4), ("C", "X", "M", "t1", 1000, 800, 1),
    ("A", "X", "M", "t2", 3000, 1500, 0.5), ("B", "X", "M", "t2", 1000, 600, 0.4), ("C", "X", "M", "t2", 2000, 2000, 1),
    ("A", "X", "M", "t3", 2000, 1000, 0.5), ("B", "X", "M", "t3", 2000, 1000, ""), ("C", "X", "M", "t3", 0, 0, 1),
    ("A", "X", "M", "t4", 1000, 400, 0.5), ("B", "X", "M", "t4", "", "", 0.4),
    ("A", "Y", "M", "u1", 4000, 3000, 0.5), ("B", "Y", "M", "u1", 4000, 1000, 0.4), ("C", "Y", "M", "u1", 1000, 1200, 1),
    ("A", "X", "M", "t1", 1000, 0, 0.5),  # a second run of a task: dropped, the first kept
]


def _harness():
    return _load("harnesses", ROOT / "benchmarks" / "harnesses.py")


def test_the_dataset_is_read_checked_and_its_unusable_runs_dropped(tmp_path):
    h = _harness()
    runs, dropped = h.read_runs(tsv(tmp_path / "f.tsv", RUNS), COLUMNS)
    assert len(runs) == 11 and runs[("M", "A", "X", "t1")] == {"input": 1000, "cached": 900, "cost": 0.5}
    assert runs[("M", "B", "X", "t3")]["cost"] is None
    assert sorted(dropped) == [("M", "A", "X", "t1", "a second run of the task"),
                               ("M", "B", "X", "t4", "no usage (empty cells)"),
                               ("M", "C", "X", "t3", "no usage (0 input tokens)"),
                               ("M", "C", "Y", "u1", "cached tokens above input tokens")]
    bad = tmp_path / "bad.tsv"
    bad.write_text("harness\tmodel\nA\tM\n")
    with pytest.raises(ValueError, match="expected"):
        h.read_runs(bad, COLUMNS)


def test_harnesses_are_compared_on_the_same_tasks_and_in_pairs(tmp_path):
    h = _harness()
    (m,) = h.compare(*h.read_runs(tsv(tmp_path / "f.tsv", RUNS), COLUMNS))
    assert m["model"] == "M" and m["harnesses"] == ["A", "B", "C"] and m["tasks"] == 5
    assert m["common_tasks"] == 2  # t1, t2: C has no usable t3 or u1, B no t4
    a, b, c = (m["by_harness"][x] for x in "ABC")
    assert (a["input_tokens"], a["cached_tokens"], a["uncached_tokens"]) == (4000, 2400, 1600)
    assert a["cached_share"] == 0.6 and a["median_run_cached_share"] == round((0.9 + 0.5) / 2, 6)
    assert b["cached_share"] == round(1100 / 2000, 6) and c["cached_share"] == round(2800 / 3000, 6)
    assert a["by_benchmark"] == {"X": {"runs": 2, "cached_share": 0.6}}
    assert (b["cost_usd"], b["priced_runs"]) == (0.8, 2)
    # The tasks left out are counted, never listed: no task of the dataset leaves compare() (its terms)
    assert m["left_out"] == {"tasks": 3, "runs": [
        {"harness": "B", "benchmark": "X", "why": "no usage (empty cells)", "count": 1},
        {"harness": "C", "benchmark": "X", "why": "no run", "count": 1},
        {"harness": "C", "benchmark": "X", "why": "no usage (0 input tokens)", "count": 1},
        {"harness": "C", "benchmark": "Y", "why": "cached tokens above input tokens", "count": 1}]}
    assert "t3" not in json.dumps(m) and "u1" not in json.dumps(m)
    pairs = {(p["a"], p["b"]): p for p in m["pairs"]}
    ab = pairs[("A", "B")]  # t1, t2, t3, u1: A 0.9/0.5/0.5/0.75 against B 0.5/0.6/0.5/0.25
    assert (ab["tasks"], ab["a_more"], ab["b_more"], ab["ties"]) == (4, 2, 1, 1)
    assert ab["a_summary"]["cached_share"] == round(6400 / 10000, 6)
    assert pairs[("A", "C")]["tasks"] == 2 and pairs[("B", "C")]["b_more"] == 2
    text = h.render_dataset("finding-the-right-fit", "rev", "abc", [m])
    assert "| A | - | 2 | 60.0% | 70.0% | 0.0M | $1.00 | 60.0% |" in text
    assert "| B | - | 2 |" in text and "(2 of 2 runs priced" not in text
    assert "| A / B | 4 | 64.0% / 38.8% |" in text and "| 2 / 1 (1) |" in text
    assert "Left out of the comparison above: 3 tasks, for 4 runs" in text and "- C, X: 1 (no run)" in text
    assert "t4" not in text
    assert "not as a ranking" in text and "SHA-256 `abc`" in text


class _Response:
    def __init__(self, data: bytes):
        self.data, self.at = data, 0

    def read(self, n=-1):
        chunk = self.data[self.at:] if n < 0 else self.data[self.at:self.at + n]
        self.at += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_the_download_is_pinned_by_hash_and_cached_outside_the_repository(tmp_path):
    import hashlib
    h = _harness()
    data = tsv(tmp_path / "src.tsv", RUNS).read_bytes()
    good = hashlib.sha256(data).hexdigest()
    urls = []

    def urlopen(req, timeout=None):
        urls.append(req.full_url)
        return _Response(data)

    rev = h.DATASETS["finding-the-right-fit"]["revision"]
    path = h.fetch("finding-the-right-fit", rev, tmp_path / "cache", sha256=good, urlopen=urlopen)
    assert path.read_bytes() == data and path.is_relative_to(tmp_path / "cache")
    assert urls == [f"https://huggingface.co/datasets/yixuanli97/finding-the-right-fit/resolve/{rev}/results/task_level.tsv"]
    h.fetch("finding-the-right-fit", rev, tmp_path / "cache", sha256=good, urlopen=urlopen)
    assert len(urls) == 1  # from the cache
    # Not the pinned file: refused loudly, and nothing left behind to be read later.
    with pytest.raises(ValueError, match="SHA-256 .* expected"):
        h.fetch("finding-the-right-fit", rev, tmp_path / "other", urlopen=urlopen)  # the pinned hash, not this file's
    assert not list((tmp_path / "other").rglob("*.tsv")) and not list((tmp_path / "other").rglob("*.part"))
    with pytest.raises(ValueError, match="outside the repository"):
        h.fetch("finding-the-right-fit", rev, ROOT / "benchmarks" / "cache", sha256=good, urlopen=urlopen)
    with pytest.raises(ValueError, match="--sha256"):
        h.fetch("finding-the-right-fit", "main", tmp_path / "cache", urlopen=urlopen)
    with pytest.raises(ValueError, match="known datasets"):
        h.parse_dataset("nope")


def test_nothing_is_downloaded_unless_dataset_is_given(tmp_path, monkeypatch):
    h = _harness()

    def no_network(*a, **k):
        raise AssertionError("downloaded without --dataset")

    monkeypatch.setattr(h.urllib.request, "urlopen", no_network)
    monkeypatch.setattr(h, "fetch", no_network)
    assert h.main(["--out", str(tmp_path / "x.md")]) == 0  # the pinned traces: no dataset


def test_the_dataset_command_on_a_local_file(tmp_path):
    import hashlib
    f = tsv(tmp_path / "f.tsv", RUNS)
    out = tmp_path / "run.md"
    env = {**os.environ, "PYTHONPATH": SRC}
    cmd = [sys.executable, str(ROOT / "benchmarks" / "harnesses.py"), "--dataset", "finding-the-right-fit",
           "--dataset-file", str(f)]
    wrong = subprocess.run(cmd, capture_output=True, text=True, timeout=60, env=env)
    assert wrong.returncode == 1 and "not the pinned one" in wrong.stderr  # a file that is not the pinned one
    # the terms, on every --dataset run, on stderr (stdout is the table)
    assert "CC BY-NC 4.0 (non-commercial; analysis only, not for training)" in wrong.stderr
    assert "you accept its terms" in wrong.stderr and "arXiv:2610.00917" in wrong.stderr
    r = subprocess.run(cmd + ["--sha256", hashlib.sha256(f.read_bytes()).hexdigest(), "--out", str(out)],
                       capture_output=True, text=True, timeout=60, env=env)
    assert r.returncode == 0, r.stderr
    assert r.stdout == out.read_text() and "## M" in r.stdout and "compared on the 2 of 5 tasks" in r.stdout
    doc = json.loads(out.with_suffix(".json").read_text())
    assert doc["runs_used"] == 11 and doc["runs_dropped"] == 4 and doc["models"][0]["common_tasks"] == 2
    assert str(tmp_path) not in r.stdout + out.with_suffix(".json").read_text()


def test_the_committed_dataset_record_holds_aggregates_and_nothing_of_the_machine():
    rec = ROOT / "benchmarks" / "runs" / "2026-12-17-finding-the-right-fit.md"
    text = rec.read_text() + rec.with_suffix(".json").read_text()
    pinned = _harness().DATASETS["finding-the-right-fit"]
    assert pinned["sha256"] in text and pinned["revision"] in text and "CC BY-NC 4.0" in text
    assert "arXiv:2610.00917" in text
    for private in {socket.gethostname(), str(Path.home()), str(ROOT), os.environ.get("USER") or "\0"} - {""}:
        assert private not in text
    assert "\tverified\t" not in text and '"task_id"' not in text  # no row of the file, no task of it
    assert "CC BY-NC 4.0 (non-commercial; analysis only, not for training)" in text
