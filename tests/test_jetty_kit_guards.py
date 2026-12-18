"""#241: follow-ups from the review of #240 (the Jetty kit's Codex and opencode arms). The download filter's
/app/results guard is pinned; a file that is not flat must name the run; of two flat names for one local file the
later write is saved; analyze.py flags a run whose record names no agent, leaves out one whose model is not the
arm's, and labels Jetty's estimate as such."""

import json

from test_jetty_agents import RUN_PATH, _agent_run, _summary
from test_jetty_benchmark import KIT, FakeJetty, an, rb, run_main

TID = "5cb9c3c9"


def test_only_app_results_is_saved_from_the_flat_layout():
    # Without the guard these would be saved: the parts after the first two would pass the name filter.
    for name in ("0040.agent--logs--code_checks.json", "0041.app--assets--prefixwise--summary.json",
                 "0042.tmp--results--fixes.md", "0043.app--resultsx--code_checks.json"):
        assert rb.local_name(RUN_PATH + name, TID) is None, name
    assert rb.local_name(RUN_PATH + "0044.app--results--code_checks.json", TID) == ["code_checks.json"]


def test_a_path_that_is_not_flat_must_name_the_run():
    assert rb.local_name("ws/task/0000/t1/results/code_checks.json", "t1") == ["code_checks.json"]
    assert rb.local_name("ws/task/0000/t2/results/code_checks.json", "t1") is None  # another run's
    assert rb.local_name("ws/task/0000/results/prefixwise/summary.json", "t1") is None  # no run named
    assert rb.local_name("ws/task/0000/t1/code_checks.json", "t1") == ["code_checks.json"]
    # with no run id given (an older caller), as before
    assert rb.local_name("ws/task/0000/t2/results/code_checks.json") == ["code_checks.json"]


def test_the_flat_counter():
    assert rb.flat_counter(RUN_PATH + "0023.app--results--prefixwise--summary.json") == 23
    assert rb.flat_counter("ws/task/0000/t1/results/code_checks.json") == -1


class TwiceWritten(FakeJetty):
    """Flat results where the run wrote prefixwise/summary.json twice (counters 7 and 31), listed later first;
    each download is the path it came from."""

    def __init__(self, **kw):
        super().__init__(flat=True, prefix="prefixwise/prefixwise-cache-bench", **kw)

    def __call__(self, method, url, headers, data):
        status, body = super().__call__(method, url, headers, data)
        path = url.split("flows-api.jetty.io", 1)[1]
        if "/trajectory/" in path and status == 200:
            doc = json.loads(body)
            if doc.get("status") == "completed":
                tid = path.rsplit("/", 1)[1]
                files = [{"path": f"{self.prefix}/0000/{tid}.runbook.{n:04d}.{name}"} for n, name in
                         ((31, "app--results--prefixwise--summary.json"),
                          (7, "app--results--prefixwise--summary.json"),
                          (3, "app--results--code_checks.json"))]
                doc["steps"]["run"]["outputs"]["results_files"] = files
                return status, json.dumps(doc).encode()
        if path.startswith("/api/v1/file/"):
            return 200, json.dumps({"writer": "wrapper", "from": path.rsplit(".", 2)[0][-4:]}).encode()
        return status, body


def test_of_two_names_for_one_file_the_later_write_is_saved(tmp_path, monkeypatch):
    from test_jetty_benchmark import arms_file
    code, _, err = run_main(["run", "--workspace", "prefixwise", "--arms-file", str(arms_file(tmp_path)), "--out",
                             str(tmp_path / "o"), "--arms", "A", "-n", "1"], TwiceWritten(), tmp_path, monkeypatch)
    assert code == 0, err
    run = tmp_path / "o" / "A" / "01-t0001"
    rec = json.loads((run / "run.json").read_text())
    assert sorted(rec["files"]) == ["code_checks.json", "prefixwise/summary.json"]
    saved = json.loads((run / "files" / "prefixwise" / "summary.json").read_text())
    assert saved["from"] == "0031"
    assert rec["superseded_paths"] == ["prefixwise/prefixwise-cache-bench/0000/t0001.runbook.0007."
                                       "app--results--prefixwise--summary.json"]


def _manifest(root, recs, arms=("A", "C", "O")):
    all_arms = json.loads(rb.ARMS.read_text())
    fm = rb.frontmatter((KIT / "RUNBOOK.md").read_text())
    (root / "manifest.json").write_text(json.dumps({
        "workspace": "prefixwise", "task": "prefixwise-cache-bench", "arms": list(arms),
        "model": "anthropic/claude-haiku-5.5", "model_provider": "openrouter",
        "arm_config": {a: all_arms[a] for a in arms},
        "arm_runtime": {a: rb.arm_runtime(all_arms[a], None, None, fm) for a in arms}, "runs": recs}))


def _codex_line(cost=0.0062):
    return "PREFIXWISE_SUMMARY " + json.dumps({**_summary("jetty-check", 120000, 100000, cost, 0.0), "agent": "codex"})


def test_a_run_whose_model_is_not_the_arms_is_left_out(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    recs = [_agent_run(root, "C", 1, "codex", "openai/gpt-5.6-luna", {"estimated_cost_usd": 0.0065},
                       check_line=_codex_line()),
            _agent_run(root, "C", 2, "codex", "gpt-5.6-luna", {"estimated_cost_usd": 0.0065},  # the same model
                       check_line=_codex_line()),
            _agent_run(root, "C", 3, "codex", "openai/gpt-6.2-sol", {"estimated_cost_usd": 0.09},
                       check_line=_codex_line(0.08))]
    _manifest(root, recs, ("C",))
    text, data = an.render(root, an.load_runs(root), None, None)
    assert data["arms"]["C"]["runs"] == 2
    assert ("C #3 (tC3) left out: Jetty ran openai/gpt-6.2-sol, not openai/gpt-5.6-luna (the arm's model "
            "override did not take)") in text


def test_a_run_whose_record_names_no_agent_is_counted_and_flagged(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    recs = [_agent_run(root, "C", 1, "codex", "openai/gpt-5.6-luna", {"estimated_cost_usd": 0.0065},
                       check_line=_codex_line())]
    nameless = _agent_run(root, "C", 2, "codex", "openai/gpt-5.6-luna", {"estimated_cost_usd": 0.0065},
                          check_line=_codex_line())
    nameless["runtime"] = {}  # neither run.json nor the trajectory names the agent
    (root / "C" / "02-tC2" / "run.json").write_text(json.dumps(nameless))
    recs.append(nameless)
    _manifest(root, recs, ("C",))
    text, data = an.render(root, an.load_runs(root), None, None)
    assert data["arms"]["C"]["runs"] == 2
    assert ("- C #2 (tC2) counted, unconfirmed: its record names no agent, so whether Jetty ran codex (the arm's "
            "override) is not known.") in text
    assert "C #1 (tC1) counted, unconfirmed" not in text


def test_arm_a_without_an_override_is_not_flagged_for_naming_no_agent(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    line = "PREFIXWISE_SUMMARY " + json.dumps({**_summary("jetty-check", 1000, 900, 0.001, 0.0),
                                               "agent": "claude-code"})
    rec = _agent_run(root, "A", 1, "claude-code", "anthropic/claude-haiku-5.5", {"estimated_cost_usd": 0.001},
                     check_line=line)
    rec["runtime"] = {}
    (root / "A" / "01-tA1" / "run.json").write_text(json.dumps(rec))
    _manifest(root, [rec], ("A",))
    text, _ = an.render(root, an.load_runs(root), None, None)
    assert "unconfirmed" not in text


def test_jettys_estimate_is_labelled_in_the_list_price_row(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    no_logs = {"writer": "agent-step", "agent": None, "log_roots": 0, "errors": 1,
               "first_error": "no Claude Code or Codex logs found"}
    recs = [_agent_run(root, "O", i, "opencode", "anthropic/claude-haiku-5.5", {"estimated_cost_usd": c},
                       files={"summary.json": no_logs}) for i, c in ((1, 0.03), (2, 0.04))]
    _manifest(root, recs, ("O",))
    text, _ = an.render(root, an.load_runs(root), None, None)
    assert ("| cost per run at list price, mean (min to max) | $0.0350 ($0.0300 to $0.0400) (Jetty's estimate, "
            "not list price) |") in text
