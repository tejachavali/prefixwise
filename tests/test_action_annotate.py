"""The GitHub Action turns `prefixwise check --json-file` findings into annotations (tools/action_annotate.py)."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("action_annotate", ROOT / "tools" / "action_annotate.py")
annotate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(annotate)


def finding(**kw):
    f = {"scenario": "default", "turn": 4, "cause": "tool_reserialize", "model": "claude-sonnet-4-6",
         "provider": "anthropic", "divergence_role": "tools", "divergence_index": 0,
         "evidence": "tool multiset of canonical hashes equal; sequence or raw bytes differ",
         "detail": None, "request_id": None, "reusable_tokens": 3329, "allowed": False}
    f.update(kw)
    return f


def report(*findings, warnings=()):
    return {"version": 1, "findings": list(findings), "warnings": list(warnings), "exit_code": 2}


def test_a_pytest_scenario_points_at_its_test_function(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_agent.py").write_text("import x\n\n\nclass TestA:\n    def test_tools(self, p):\n        pass\n")
    f = finding(scenario="tests/test_agent.py::TestA::test_tools[shuffled]", fix="Send tools in a fixed order.",
                fix_status="proven")
    [line] = annotate.annotations(report(f), tmp_path)
    assert line.startswith("::error file=tests/test_agent.py,line=5,title=prefixwise check%3A tool_reserialize::")
    assert "turn 4: first changed block tools[0]" in line
    assert "Fix: Send tools in a fixed order. (proven)" in line


def test_without_a_file_the_annotation_names_the_scenario(tmp_path):
    [line] = annotate.annotations(report(finding()), tmp_path)
    assert line.startswith("::error title=prefixwise check%3A tool_reserialize::scenario default, turn 4")
    assert "file=" not in line


def test_turns_of_one_scenario_and_cause_are_one_annotation(tmp_path):
    lines = annotate.annotations(report(finding(turn=4), finding(turn=6), finding(turn=2, cause="volatile_system",
                                        divergence_role="system", divergence_index=3)), tmp_path)
    assert len(lines) == 2
    assert "turns 4, 6" in lines[0] and "volatile_system" in lines[1]


def test_allowed_findings_are_notices_and_warnings_are_warnings(tmp_path):
    lines = annotate.annotations(report(finding(allowed=True), warnings=["system prompt holds a date"]), tmp_path)
    assert lines[0].startswith("::notice ") and "Allowed by the allow-list" in lines[0]
    assert lines[1] == "::warning title=prefixwise check::system prompt holds a date"


def test_values_are_escaped_and_paths_stay_in_the_workspace(tmp_path):
    (tmp_path / "secret.py").write_text("def test_x(): pass\n")
    evil = finding(scenario="../" + tmp_path.name + "/secret.py::test_x", evidence="50%\nnext::line")
    [line] = annotate.annotations(report(evil), tmp_path / "sub")
    assert "file=" not in line                  # outside the workspace: no file
    assert "50%25%0Anext::line" in line         # message data: %, newline escaped
    weird = finding(scenario="a,b:c.py::t")
    (tmp_path / "a,b:c.py").write_text("def t(): pass\n")
    [line] = annotate.annotations(report(weird), tmp_path)
    assert "file=a%2Cb%3Ac.py,line=1" in line   # property values: comma and colon escaped


def test_errors_stop_at_githubs_limit_and_say_how_many_more(tmp_path):
    many = [finding(scenario=f"s{i}") for i in range(15)]
    lines = annotate.annotations(report(*many), tmp_path)
    assert sum(x.startswith("::error ") for x in lines) == 10
    assert any(x.startswith("::notice ") and "5 more failing findings" in x for x in lines)


def test_the_script_never_fails_the_job(tmp_path):
    bad = tmp_path / "r.json"
    bad.write_text("{not json")
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "action_annotate.py"), str(bad)],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0 and "::warning" in r.stdout
    good = tmp_path / "g.json"
    good.write_text(json.dumps(report(finding())))
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "action_annotate.py"), str(good)],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0 and r.stdout.startswith("::error ")


def test_the_action_annotates_after_the_check_without_changing_its_exit_code():
    action = (ROOT / "action.yml").read_text()
    step = action[action.index("prefixwise check \"${args[@]}\""):]
    assert 'tools/action_annotate.py" "$report"' in step
    assert step.index("action_annotate.py") < step.index("exit $code")


def test_a_method_resolves_within_its_class_and_keeps_its_case_id(tmp_path):
    (tmp_path / "t.py").write_text("class TestA:\n    def test_tools(self):\n        pass\n\nclass TestB:\n    def test_tools(self):\n        pass\n")
    a, b = annotate.annotations(report(finding(scenario="t.py::TestA::test_tools"),
                                       finding(scenario="t.py::TestB::test_tools")), tmp_path)
    assert a.startswith("::error file=t.py,line=2,") and b.startswith("::error file=t.py,line=6,")


def test_a_parameter_id_with_double_colons_keeps_the_function_and_the_case(tmp_path):
    (tmp_path / "t.py").write_text("import pytest\n\n\ndef test_tools(p):\n    pass\n")
    [line] = annotate.annotations(report(finding(scenario="t.py::test_tools[x::y]")), tmp_path)
    assert line.startswith("::error file=t.py,line=4,") and "case [x::y]" in line


def test_an_uncertain_location_is_left_out(tmp_path):
    (tmp_path / "t.py").write_text("def test_a(): pass\n\ndef test_a(): pass\n")       # defined twice
    (tmp_path / "u.py").write_text("def other(): pass\n")                             # not defined
    (tmp_path / "v.py").write_text("def test_c(:\n")                                   # does not parse
    lines = annotate.annotations(report(finding(scenario="t.py::test_a"), finding(scenario="u.py::test_b"),
                                        finding(scenario="v.py::test_c")), tmp_path)
    assert len(lines) == 3 and not any("file=" in x for x in lines)
    assert all("scenario " in x for x in lines)
