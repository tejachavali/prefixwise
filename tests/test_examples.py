"""The files in examples/ back the README, docs/USE_CASES.md and docs/opentelemetry.md; keep their verdicts pinned."""

import json
from pathlib import Path

from prefixwise import trace_file
from prefixwise.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_turn_pair_is_volatile_system(capsys):
    main(["explain", str(EXAMPLES / "turn1.json"), str(EXAMPLES / "turn2.json"), "--json"])
    [res] = json.loads(capsys.readouterr().out)
    assert res["cause"] == "volatile_system"
    assert res["divergence"]["role"] == "system"


def test_session_has_the_two_documented_regressions(capsys):
    assert main(["explain", str(EXAMPLES / "session.jsonl"), "--json", "--fail-on-waste"]) == 2
    causes = [r["cause"] for r in json.loads(capsys.readouterr().out)]
    assert causes == ["first_write", "none", "tool_result_mutation", "tool_reserialize"]


def test_trace_file_shows_the_agent_but_does_not_verify_a_claim_with_missing_cache_count(capsys):
    assert main(["inspect", str(EXAMPLES / "trace.otlp.jsonl"), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["graph"]["records"], report["graph"]["linked"]) == (5, 4)
    rows = trace_file.load(str(EXAMPLES / "trace.otlp.jsonl"))["records"]
    claim, = [r for r in rows if r["cause"] == "tool_reserialize"]
    assert claim["avoidable_tokens"] == 3000 and claim["cached_tokens"] is None and claim["invalid"]
    assert report["review"]["status"] == "abstain" and not report["review"]["findings"]
    assert report["review"]["requests"]["invalid"] == 1 and report["review"]["requests"]["judged"] == 2
