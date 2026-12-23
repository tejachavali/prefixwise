"""The GitHub Action's one pull request comment (tools/action_comment.py): what it says about a `prefixwise check
--json-file` report, with and without an earlier run, and that it is updated in place and never fails the job."""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from prefixwise import check
from prefixwise.pricing import PriceTable

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "action_comment.py"
MODEL = "claude-sonnet-5-5"
BASELINE = {"models": {MODEL: {"provider": "anthropic", "turns_per_month": 100_000,
                               "eligible_turns_per_month": 100_000, "mean_reusable_tokens": 10_000}}}
# 100,000 turns x 10,000 tokens x ($2.50 written - $0.20 read) a million, were every turn to miss
FULL = 100_000 * 10_000 * PriceTable.load().miss_rate(MODEL, "anthropic", 10_000)


def run(scenarios, baseline=None, allow=None, exit_code=0, fail_on=check.DEFAULT_FAIL_ON, model=MODEL,
        refused=0):
    """A report from {scenario: [cause of each turn after the first]}, as the check writes it. `model`: one, or
    {scenario: model, or the model of each turn}. `refused`: requests to a path the mock does not serve."""
    def on(s, i):
        m = model if isinstance(model, str) else model[s]
        return m if isinstance(m, str) else m[i]
    rows = [{"session_id": s, "model": on(s, i), "provider": "anthropic",
             "cause": c, "status": 200 if c else 500,
             "avoidable_tokens": 0 if c in ("none", "first_write", "unknown", None) else 2000,
             "divergence_role": "tools", "divergence_index": 0, "evidence": "PROMPT-ADJACENT"}
            for s, causes in scenarios.items() for i, c in enumerate(("first_write", *causes))]
    rep = check.judge(rows, fail_on, allow, reached=len(rows) + refused)
    rep.agent_exit = exit_code
    check.project(rep, baseline, PriceTable.load())
    return rep.to_dict()


class GitHub:
    """The three issue-comment calls, as api.github.com answers them (REST: issues/comments)."""

    def __init__(self, comments=(), status=None):
        self.comments, self.calls = list(comments), []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def reply(self, code, body):
                raw = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def handle_any(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n)) if n else None
                outer.calls.append((self.command, self.path, self.headers.get("Authorization")))
                if status:
                    return self.reply(status, {"message": "Resource not accessible by integration"})
                if self.command == "GET":
                    page = int(re.search(r"[?&]page=(\d+)", self.path)[1])
                    return self.reply(200, outer.comments[(page - 1) * 100:page * 100])
                if self.command == "POST":
                    outer.comments.append({"id": 1000 + len(outer.comments), "body": body["body"],
                                           "user": {"login": "github-actions[bot]"}})
                    return self.reply(201, outer.comments[-1])
                found = next(c for c in outer.comments if c["id"] == int(self.path.rsplit("/", 1)[1]))
                found["body"] = body["body"]
                return self.reply(200, found)

            do_GET = do_POST = do_PATCH = handle_any

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self): return self

    def __exit__(self, *a):
        self.server.shutdown()
        self.server.server_close()


def env_for(tmp_path, github=None, event=None):
    (tmp_path / "event.json").write_text(json.dumps(
        {"pull_request": {"number": 7, "head": {"sha": "abcdef1234567"}}} if event is None else event))
    return {**os.environ, "GITHUB_EVENT_PATH": str(tmp_path / "event.json"), "GITHUB_REPOSITORY": "o/r",
            "GITHUB_API_URL": github.url if github else "http://127.0.0.1:9", "COMMENT_TOKEN": "tok",
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"), "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}


def comment(tmp_path, after, before=None, github=None, event=None):
    """(what the script put in the job summary, its stdout)"""
    (tmp_path / "after.json").write_text(json.dumps(after))
    args = [str(tmp_path / "after.json")]
    if before is not None:
        (tmp_path / "before.json").write_text(before if isinstance(before, str) else json.dumps(before))
        args.append(str(tmp_path / "before.json"))
    (tmp_path / "summary.md").write_text("")
    r = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, timeout=60,
                       env=env_for(tmp_path, github, {} if github is None and event is None else event))
    assert r.returncode == 0, r.stderr
    return (tmp_path / "summary.md").read_text(), r.stdout


def title(body):
    return re.search(r"^### (.*)$", body, re.M)[1]


GOOD, BAD = {"t.py::test_a": ["none", "none"]}, {"t.py::test_a": ["tool_reserialize", "none"]}


def test_a_new_cause_is_a_regression_with_its_fix_and_the_projected_cost_change(tmp_path):
    body, _ = comment(tmp_path, run(BAD, BASELINE), run(GOOD))  # (the earlier run needs no baseline of its own)
    assert title(body) == "Prefixwise: regression, `tool_reserialize` is new or on more turns"
    assert "**Send the same tools in the same order, written the same way, on every request.**" in body
    assert "on 1 turn in 1 scenario: `t.py::test_a`, turn 2, first changed block `tools[0]`" in body
    half = f"${FULL / 2:,.0f}"
    assert f"| `{MODEL}` | $0 | {half} | +{half} |" in body
    assert "The earlier run named nothing to change, so there is no fix to check." in body
    assert "PROMPT-ADJACENT" not in body


def test_a_fix_shows_as_not_in_this_run_and_the_cost_goes_down(tmp_path):
    body, _ = comment(tmp_path, run(GOOD, BASELINE), run(BAD))
    assert title(body) == "Prefixwise: no regression found in the causes this check judges"
    assert "Not in this run: `tool_reserialize`, on 1 turn before, none now." in body
    assert "does not prove" in body
    assert f"| ${FULL / 2:,.0f} | $0 | -${FULL / 2:,.0f} |" in body


def test_what_was_there_before_is_still_there_and_no_regression(tmp_path):
    body, _ = comment(tmp_path, run(BAD), run(BAD))
    assert title(body) == "Prefixwise: no regression, what was found was there before"
    assert "Still there: `tool_reserialize`, on 1 turn before, 1 now." in body
    worse, _ = comment(tmp_path, run({"t.py::test_a": ["tool_reserialize"] * 2}), run(BAD))  # both turns, was one
    assert "regression, `tool_reserialize`" in title(worse)


@pytest.mark.parametrize("before, why", [
    (None, "no earlier run"),                                              # nothing to compare with
    ({"t.py::other": ["none"]}, "2 scenarios are in only one of the two runs"),  # the finding's test is new
])
def test_without_a_like_for_like_run_a_finding_is_not_called_a_regression(tmp_path, before, why):
    body, _ = comment(tmp_path, run(BAD, BASELINE), before and run(before))
    assert title(body) == "Prefixwise: avoidable cost found, not determined whether this change added it"
    assert why in body and "| before |" not in body


def test_an_incomplete_earlier_run_cannot_make_a_finding_new(tmp_path):
    body, _ = comment(tmp_path, run(BAD, BASELINE), run(GOOD, exit_code=1))
    assert "not determined whether" in title(body) and "| before |" not in body
    assert "Earlier run: The command exited 1" in body


def test_an_incomplete_rerun_is_never_called_a_regression(tmp_path):
    """Each run is incomplete in its own way, and each shows a cause that the complete earlier run did not have."""
    for causes, exit_code, why in ((["tool_reserialize", "none"], 1, "The command exited 1"),
                                   (["tool_reserialize", None], 0, "1 request failed or could not be read"),
                                   (["tool_reserialize", "unknown"], 0, "The cause was not determined for 1 request")):
        body, _ = comment(tmp_path, run({"t.py::test_a": causes}, BASELINE, exit_code=exit_code), run(GOOD))
        assert title(body) == "Prefixwise: avoidable cost found, not determined whether this change added it"
        assert "regression" not in body and why in body and "| before |" not in body
        assert "Send the same tools in the same order" in body  # what it did find is still named


def test_a_run_the_mock_refused_more_requests_of_cannot_show_a_regression(tmp_path):
    """A refused request may have ended a scenario early, in either run. The same number in both (an agent that counts
    tokens or asks for embeddings, which the mock does not serve) says nothing changed."""
    for before, after in ((0, 1), (1, 0)):
        body, _ = comment(tmp_path, run(BAD, BASELINE, refused=after), run(GOOD, refused=before))
        assert title(body) == "Prefixwise: avoidable cost found, not determined whether this change added it"
        assert f"Requests the mock refused: {before} in the earlier run, {after} in this one." in body
        assert "| before |" not in body
    body, _ = comment(tmp_path, run(BAD, BASELINE, refused=2), run(GOOD, refused=2))
    assert "regression, `tool_reserialize`" in title(body) and "| before |" in body


def test_an_incomplete_run_is_not_determined_never_a_pass(tmp_path):
    for after in (run(GOOD, exit_code=1), run({"t.py::test_a": ["none", "unknown"]}), run({"t.py::test_a": ["none", None]}),
                  run({}), run(BAD, exit_code=1)):
        body, _ = comment(tmp_path, after, run(BAD, BASELINE))
        assert title(body) == "Prefixwise: not determined", body
        assert "| before |" not in body
    body, _ = comment(tmp_path, run(GOOD, exit_code=1), run(BAD))
    assert "Not determined: `tool_reserialize` was on 1 turn before." in body


def test_a_partial_dollar_figure_is_a_dash_and_there_is_no_table(tmp_path):
    body, _ = comment(tmp_path, run(BAD), run(GOOD))                       # no baseline
    assert "Projected cost of this cause: -" in body and "prefixwise export --baseline" in body
    other = {"models": {"claude-opus-5-5": BASELINE["models"][MODEL]}}
    unpriced = {"models": {"mystery-9": BASELINE["models"][MODEL]}}
    for after in (run(BAD, other), run(BAD, unpriced, model="mystery-9")):
        body, _ = comment(tmp_path, after, run(GOOD))
        assert "Projected cost of this cause: -" in body and "| before |" not in body and "$" not in body
        assert "Dollars for `" in body


def test_an_avoidable_cause_outside_the_gate_is_listed_and_withholds_the_table(tmp_path):
    body, _ = comment(tmp_path, run({"t.py::test_a": ["none", "history_edit"]}, BASELINE), run(BAD))
    assert "`history_edit` on 1 turn" in body and "| before |" not in body


def test_allowed_findings_are_not_new(tmp_path):
    body, _ = comment(tmp_path, run(BAD, allow=[{"cause": "*"}]))
    assert title(body) == "Prefixwise: every finding is on the allow-list"


def test_allowed_findings_are_in_the_cost_table_and_it_says_so(tmp_path):
    two = {"a": ["tool_reserialize"], "b": ["tool_reserialize"]}
    body, _ = comment(tmp_path, run(two, BASELINE, allow=[{"scenario": "a"}]), run(two))
    assert f"| ${FULL:,.0f} | ${FULL:,.0f} | $0 |" in body and "1 finding on the allow-list included" in body


@pytest.mark.parametrize("before, after", [
    (["volatile_system", "volatile_system"], ["tool_reserialize", "tool_reserialize"]),        # another judged cause
    (["volatile_system", "volatile_system"], ["tool_catalog_change", "tool_catalog_change"]),  # a legitimate one
    (["volatile_system", "volatile_system"], ["none"]),                                        # a shorter run
])
def test_a_cause_another_one_can_hide_is_never_called_gone(tmp_path, before, after):
    """A turn gets one cause, so a turn that missed for another reason does not show the first cause is fixed."""
    body, _ = comment(tmp_path, run({"s": after}, BASELINE), run({"s": before}))
    assert "Not determined: `volatile_system` was on 2 turns before." in body and "Not in this run" not in body
    assert "| before |" not in body or f"| ${FULL:,.0f} | ${FULL:,.0f} | $0 |" in body  # never a saving


@pytest.mark.parametrize("before, after", [
    ([], ["tool_reserialize"]),                                    # the earlier run had no turn that could show it
    (["tool_reserialize"] * 2, ["tool_reserialize"] * 3),          # every turn before, every turn now
    (["volatile_system"], ["tool_reserialize"]),                   # the earlier cause could have hidden it
])
def test_a_finding_the_earlier_run_could_not_have_shown_is_not_a_regression(tmp_path, before, after):
    keep = {"other": ["none"]}
    body, _ = comment(tmp_path, run({"s": after, **keep}, BASELINE), run({"s": before, **keep}))
    assert "not determined whether" in title(body)


def test_a_run_on_another_model_has_no_cost_table(tmp_path):
    both = {"models": {m: BASELINE["models"][MODEL] for m in (MODEL, "claude-opus-5-5")}}
    body, _ = comment(tmp_path, run(BAD, both), run(BAD, model="claude-opus-5-5"))
    assert "| before |" not in body and "same models in the same order" in body


def test_models_swapped_between_scenarios_of_equal_length_have_no_cost_table(tmp_path):
    """Turns per scenario and turns per model are the same in both runs; which scenario ran on which model is not."""
    opus = "claude-opus-5-5"
    both = {"models": {m: BASELINE["models"][MODEL] for m in (MODEL, opus)}}
    same = {"a": ["tool_reserialize"] * 2, "b": ["none"] * 2}
    body, _ = comment(tmp_path, run(same, both, model={"a": opus, "b": MODEL}), run(same, model={"a": MODEL, "b": opus}))
    assert "| before |" not in body and "same models in the same order in every scenario" in body
    body, _ = comment(tmp_path, run(same, both, model={"a": opus, "b": MODEL}), run(same, model={"a": opus, "b": MODEL}))
    assert "| before |" in body  # the same models in the same scenarios still compare


def test_models_swapped_within_a_scenario_have_no_cost_table(tmp_path):
    """AABB against BBAA: one scenario, the same turns on each model, and turn 2 misses in both. Only the order of the
    models differs, so the table would move the miss from one model's price to the other's."""
    a, b = MODEL, "claude-opus-5-5"
    both = {"models": {m: BASELINE["models"][MODEL] for m in (a, b)}}
    same = {"s": ["tool_reserialize", "first_write", "none"]}
    body, _ = comment(tmp_path, run(same, both, model={"s": [b, b, a, a]}), run(same, model={"s": [a, a, b, b]}))
    assert "| before |" not in body and "same models in the same order in every scenario" in body
    body, _ = comment(tmp_path, run(same, both, model={"s": [a, a, b, b]}), run(same, model={"s": [a, a, b, b]}))
    assert "| before |" in body  # the same order still compares


def test_the_same_scenarios_run_in_another_order_cost_the_same(tmp_path):
    """Before Python 3.12, sum() of the same floats in another order can differ in the last digit."""
    models = {"a": MODEL, "b": "claude-opus-5-5", "c": "claude-fable-5-1"}
    same = {"a": ["tool_reserialize", "none", "none"], "b": ["tool_reserialize", "none"],
            "c": ["tool_reserialize", "tool_reserialize", "none"]}
    base = {"models": {m: {"provider": "anthropic", "eligible_turns_per_month": n, "mean_reusable_tokens": 25_500}
                       for m, n in zip(models.values(), (713_000, 457_000, 273_000))}}
    body, _ = comment(tmp_path, run(same, base, model=models), run(dict(reversed(same.items())), base, model=models))
    assert re.search(r"\| Total \| (\S+) \| \1 \| \$0 \|", body)


def test_an_unreadable_or_old_earlier_report_is_said_and_costs_nothing_else(tmp_path):
    for before in ("{nope", "[]", '{"version": 1, "findings": []}', '{"first": 3, "summary": {"eligible_turns_by_scenario": 4}}'):
        body, _ = comment(tmp_path, run(BAD), before)
        assert "could not be compared" in body and "Send the same tools" in body


def test_scenario_names_cannot_write_markdown_or_mention_anyone(tmp_path):
    evil = "x`\n\n@everyone <img src=x> | [a](http://b)"
    body, _ = comment(tmp_path, run({evil: ["tool_reserialize"]}))
    assert "`x' @everyone <img src=x> | [a](http://b)`" in body


def test_the_comment_is_made_once_and_then_updated_in_place(tmp_path):
    # A person's comment that opens with the marker is not the Action's: it is neither edited nor taken for it.
    marker = "<!-- prefixwise check -->"
    others = [{"id": i, "body": marker if i == 3 else "hello", "user": {"login": "someone"}} for i in range(120)]
    with GitHub(others) as gh:
        _, out = comment(tmp_path, run(BAD), github=gh)
        assert len(gh.comments) == 121 and gh.comments[-1]["body"].startswith(marker)
        assert "abcdef1" in gh.comments[-1]["body"]
        comment(tmp_path, run(GOOD), github=gh)
        assert len(gh.comments) == 121 and "no regression found" in gh.comments[-1]["body"]
        assert gh.comments[3]["body"] == marker
        assert [c[0] for c in gh.calls] == ["GET", "GET", "POST", "GET", "GET", "PATCH"]
        assert gh.calls[0][1].startswith("/repos/o/r/issues/7/comments") and gh.calls[0][2] == "Bearer tok"


def test_every_comment_says_what_was_uploaded(tmp_path):
    for after in (run(BAD), run(GOOD), run({})):
        body, _ = comment(tmp_path, after)
        assert "Prefixwise uploaded nothing" in body and "never prompt text" in body


def test_no_permission_or_no_pull_request_leaves_the_job_summary_and_never_fails(tmp_path):
    with GitHub(status=403) as gh:
        body, out = comment(tmp_path, run(BAD), github=gh)
        assert "regression" in body or "avoidable cost found" in body
        assert "::notice " in out and "pull-requests: write" in out
    with GitHub() as gh:
        body, out = comment(tmp_path, run(BAD), github=gh, event={"ref": "refs/heads/main"})
        assert body and gh.calls == [] and "::" not in out
    with GitHub(status=500) as gh:
        _, out = comment(tmp_path, run(BAD), github=gh)
        assert "500" in out and "permissions" not in out
    body, out = comment(tmp_path, {"version": 1, "findings": []})  # written by an older Prefixwise
    assert body == "" and "::notice " in out


# -- the Action's own step, run as the runner runs it --------------------------------------

AGENT = """
import json, os, sys, urllib.request
tools = [{"name": n, "input_schema": {"type": "object"}} for n in ("read", "write", "grep")]
msgs = [{"role": "user", "content": "hi"}]
for i in range(2):
    body = {"model": "claude-sonnet-5-5", "max_tokens": 5, "messages": msgs,
            "tools": tools[i:] + tools[:i] if sys.argv[1] == "bad" else tools,
            "system": [{"type": "text", "text": "careful " * 900, "cache_control": {"type": "ephemeral"}}]}
    req = urllib.request.Request(os.environ["ANTHROPIC_BASE_URL"] + "/v1/messages", json.dumps(body).encode(),
                                 {"content-type": "application/json", "x-api-key": "k",
                                  "x-prefixwise-session-id": "t.py::test_agent"})
    r = json.loads(urllib.request.urlopen(req, timeout=20).read())
    result = [{"type": "tool_result", "tool_use_id": r["content"][0]["id"], "content": "ok"}] \\
        if r["stop_reason"] == "tool_use" else "next"
    msgs = msgs + [{"role": "assistant", "content": r["content"]}, {"role": "user", "content": result}]
sys.exit(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
"""


def default(name):
    block = (ROOT / "action.yml").read_text().split(f"\n  {name}:\n")[1]
    return re.search(r'^    default: "(.*)"$', block, re.M)[1]


def action_step(tmp_path, github, command, **inputs):
    """The Action's check step, then its comment step, in bash, with the inputs' own defaults. The check's result."""
    text, comment_step = (ROOT / "action.yml").read_text().split("- name: prefixwise check\n")[1].split(
        "    - name: Pull request comment\n")
    script, post = (re.sub(r"^ {8}", "", t.split("      run: |\n")[1], flags=re.M) for t in (text, comment_step))
    assert "if: ${{ !cancelled() && steps.check.outputs.report }}" in comment_step  # also after a failed check
    assert "github.token" not in text and "COMMENT_TOKEN: ${{ github.token }}" in comment_step
    names = {"FAIL_ON": "fail-on", "STRICT": "strict", "ALLOW": "allow", "BASELINE": "baseline",
             "ALLOW_EMPTY": "allow-empty"}
    assert "BEFORE: ${{ inputs.before }}" in comment_step and default("before") == ""
    assert all(f"{k}: ${{{{ inputs.{v} }}}}" in text for k, v in names.items())
    (tmp_path / "agent.py").write_text(AGENT)
    (tmp_path / "t.py").write_text("import os\n\ndef test_agent():\n    pass\n")
    (tmp_path / "bin").mkdir(exist_ok=True)
    for name, line in (("python", f'exec "{sys.executable}" "$@"'), ("prefixwise", f'exec "{sys.executable}" -m prefixwise "$@"')):
        (tmp_path / "bin" / name).write_text(f"#!/bin/sh\n{line}\n")
        (tmp_path / "bin" / name).chmod(0o755)
    env = {**env_for(tmp_path, github), **{k: inputs.get(k, default(v)) for k, v in names.items()},
           "COMMAND": command, "RUNNER_TEMP": str(tmp_path), "GITHUB_OUTPUT": str(tmp_path / "out"),
           "GITHUB_ACTION_PATH": str(ROOT), "PYTHONPATH": str(ROOT / "src"),
           "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}"}
    for k in ("ANTHROPIC_BASE_URL", "OPENAI_BASE_URL", "PREFIXWISE_URL", "PREFIXWISE_CHECK"):
        env.pop(k, None)
    bash = ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c"]
    (tmp_path / "out").write_text("")
    r = subprocess.run([*bash, script], env={k: v for k, v in env.items() if k != "COMMENT_TOKEN"}, cwd=tmp_path,
                       capture_output=True, text=True, timeout=120)
    report = re.search(r"^report=(.+)$", (tmp_path / "out").read_text(), re.M)[1]
    c = subprocess.run([*bash, post], env={**env, "REPORT": report, "BEFORE": inputs.get("BEFORE", "")}, cwd=tmp_path,
                       capture_output=True, text=True, timeout=60)
    assert c.returncode == 0 and "::" not in c.stdout, c.stdout + c.stderr
    return r


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_the_action_fails_the_job_by_default_and_only_never_turns_that_off(tmp_path):
    with GitHub() as gh:
        r = action_step(tmp_path, gh, "python agent.py good")
        assert r.returncode == 0, r.stdout + r.stderr
        for command, code in (("python agent.py bad", 2),     # a finding
                              ("python agent.py good 3", 1),  # a failed command
                              ("python agent.py good 3 | cat", 1),       # ... before a pipe
                              ("python agent.py good 3\ntrue", 1),       # ... on a line that is not the last
                              ("true", 1)):                   # nothing was checked
            assert action_step(tmp_path, gh, command).returncode == code, command
            assert action_step(tmp_path, gh, command, FAIL_ON="never").returncode == 0, command


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_the_action_step_comments_and_annotates_whether_or_not_the_job_fails(tmp_path):
    with GitHub() as gh:
        r = action_step(tmp_path, gh, "python agent.py good")
        assert r.returncode == 0, r.stdout + r.stderr
        report = re.search(r"^report=(.*)$", (tmp_path / "out").read_text(), re.M)[1]
        r = action_step(tmp_path, gh, "python agent.py bad", BEFORE=report)
        assert r.returncode == 2, r.stdout + r.stderr  # the default: the job fails, and the comment is still made
        assert "::error file=t.py,line=3,title=prefixwise check%3A tool_reserialize::" in r.stdout
        assert len(gh.comments) == 1 and "regression, `tool_reserialize`" in gh.comments[0]["body"]
        assert "regression, `tool_reserialize`" in (tmp_path / "summary.md").read_text()
        assert action_step(tmp_path, gh, "python agent.py good 3").returncode == 1  # a failed command: not determined
        assert "not determined" in title(gh.comments[0]["body"]) and len(gh.comments) == 1
        assert action_step(tmp_path, gh, "python agent.py bad", FAIL_ON="tool_reserialize").returncode == 2
        assert action_step(tmp_path, gh, "python agent.py bad", FAIL_ON="volatile_system").returncode == 0
        assert action_step(tmp_path, gh, "python agent.py bad", FAIL_ON="typo").returncode == 2
        # No report for this commit: the last one's verdict does not stay up.
        assert title(gh.comments[0]["body"]) == "Prefixwise: not determined" and "see the job log" in gh.comments[0]["body"]
