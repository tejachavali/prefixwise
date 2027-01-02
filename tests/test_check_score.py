"""The cache-friendliness score in `prefixwise check` (#382): per request, its avoidable tokens over its prompt
tokens; for the run, the two sums divided. Not gated: the exit code is the gate's alone.

The rows are the ledger's columns as `check.rows_since` reads them (check.ROW_COLUMNS), with the token counts the
proxy and the importers write.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

from prefixwise import check
from prefixwise.ledger import Ledger, LedgerEntry

ROOT = Path(__file__).resolve().parents[1]
SRC = str(ROOT / "src")


def row(cause, prompt, cached, avoidable=0, session="s1", model="claude-opus-5-5", status=200):
    """One ledger row as check.rows_since returns it."""
    r = dict.fromkeys(check.ROW_COLUMNS)
    r.update(session_id=session, model=model, provider="anthropic", cause=cause, status=status,
             prompt_tokens=prompt, cached_tokens=cached, avoidable_tokens=avoidable)
    return r


def test_the_score_is_avoidable_over_prompt_tokens_per_request_and_for_the_run():
    rows = [row("first_write", 20000, 0),
            row("none", 20500, 20000),
            row("tool_reserialize", 21000, 0, avoidable=20500),  # waste: the previous prompt, unread
            row("none", 21500, 21000)]
    rep = check.judge(rows, check.DEFAULT_FAIL_ON, mock=False)
    sc = rep.score
    assert (sc.requests, sc.prompt_tokens, sc.cached_tokens, sc.avoidable_tokens) == (4, 83000, 41000, 20500)
    assert sc.avoidable_share == round(20500 / 83000, 6) and sc.hit_rate == round(41000 / 83000, 6)
    assert [(r.turn, r.cause, r.score) for r in sc.requests_scored] == [
        (1, "first_write", 0.0), (2, "none", 0.0), (3, "tool_reserialize", round(20500 / 21000, 6)), (4, "none", 0.0)]
    # the gate is unchanged by it: the finding carries the same tokens, and it still fails the run
    assert len(rep.findings) == 1 and rep.findings[0].reusable_tokens == 20500 and rep.exit_code == 2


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
    sc = check.judge(rows, check.DEFAULT_FAIL_ON, mock=False).score
    assert sc.avoidable_tokens == 0 and sc.avoidable_share == 0.0
    assert all(r.avoidable_tokens == 0 and r.score == 0.0 for r in sc.requests_scored)
    assert sc.not_counted_tokens == {"evicted": 10500, "routing_miss": 11000, "ttl_expired": 11500}
    # a miss nothing explains is neither counted nor excused: it is shown apart
    assert sc.unexplained_tokens == 5500 and sc.unexplained_share == round(5500 / 65500, 6)


def test_failed_requests_and_empty_prompts_are_not_scored():
    rows = [row("first_write", 3000, 0), row(None, 0, 0, status=500), row("none", 0, 0)]
    sc = check.judge(rows, check.DEFAULT_FAIL_ON).score
    assert sc.requests == 2 and [r.turn for r in sc.requests_scored] == [1, 3]  # turn numbers count the failure
    assert sc.requests_scored[1].score is None  # no prompt tokens: no score, not a perfect one
    empty = check.judge([], check.DEFAULT_FAIL_ON, allow_empty=True)
    assert empty.score.avoidable_share is None and empty.score.hit_rate is None
    assert empty.to_dict()["score"]["avoidable_share"] is None and empty.to_dict()["score"]["mock"] is False


def test_the_score_in_the_json_report_and_the_text_output_unchanged():
    rows = [row("first_write", 4000, 0), row("volatile_system", 4200, 0, avoidable=4000), row("none", 4400, 4200)]
    rep = check.judge(rows, ("tool_reserialize",), mock=False)  # not gated: still scored
    d = rep.to_dict()
    assert d["score"] == {"avoidable_share": round(4000 / 12600, 6), "hit_rate": round(4200 / 12600, 6),
                          "unexplained_share": 0.0, "requests": 3, "prompt_tokens": 12600, "cached_tokens": 4200,
                          "avoidable_tokens": 4000, "unexplained_tokens": 0,
                          "not_counted": ["evicted", "routing_miss", "ttl_expired"], "not_counted_tokens": {},
                          "mock": False}
    assert d["request_scores"][1] == {"scenario": "s1", "turn": 2, "model": "claude-opus-5-5",
                                      "cause": "volatile_system", "prompt_tokens": 4200, "cached_tokens": 0,
                                      "avoidable_tokens": 4000, "score": round(4000 / 4200, 6)}
    json.dumps(d)  # plain JSON
    # The text output is as before the score: a passing run is its verdict line alone.
    assert check.render(rep) == "PASS: 0 findings in 1 scenario, 2 eligible of 3 requests"


def test_under_the_mock_the_score_is_a_share_of_requests():
    """The mock answers every request as 2,000 prompt tokens, all read or none: a waste miss counts 2,000 avoidable
    tokens, so the run's score is the share of requests that missed avoidably (1 of 4 here)."""
    rows = [row("first_write", 2000, 0), row("none", 2000, 2000), row("tool_reserialize", 2000, 0, avoidable=2000),
            row("none", 2000, 2000)]
    rep = check.judge(rows, ())
    assert rep.score.avoidable_share == 0.25 and rep.score.hit_rate == 0.5
    assert rep.to_dict()["score"]["mock"] is True
    assert "Score" not in check.render(rep)


def test_the_score_from_a_real_ledger(tmp_path):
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
    assert sc.avoidable_share == round(7400 / 28200, 6)


def test_check_bodies_json_carries_the_score():
    env = {**os.environ, "PYTHONPATH": SRC}
    r = subprocess.run([sys.executable, "-m", "prefixwise", "check", "--json", "--bodies",
                        str(ROOT / "examples" / "session.jsonl")], capture_output=True, text=True, env=env, timeout=60)
    d = json.loads(r.stdout)
    assert d["score"]["requests"] == d["summary"]["requests"] == len(d["request_scores"]) == 4
    assert d["score"]["mock"] is False  # saved trajectories: the provider's own token counts
    got = [(x["turn"], x["cause"], x["prompt_tokens"], x["cached_tokens"]) for x in d["request_scores"]]
    assert got == [(1, "first_write", 4200, 0), (2, "none", 4350, 4096), (3, "tool_result_mutation", 4400, 1024),
                   (4, "tool_reserialize", 4400, 0)]
    # The score's avoidable tokens are the rows' (the gate's findings carry the same).
    wasted = [x["avoidable_tokens"] for x in d["request_scores"] if x["avoidable_tokens"]]
    assert wasted == [f["reusable_tokens"] for f in d["findings"]] and len(wasted) == 2
    assert d["score"]["avoidable_tokens"] == sum(wasted) and d["score"]["prompt_tokens"] == 17350
