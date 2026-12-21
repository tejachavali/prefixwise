#!/usr/bin/env python3
"""GitHub annotations from a `prefixwise check --json-file` report, for the Action (action.yml).

One `::error` per scenario and cause that failed the gate, placed on the test function when the
scenario is a pytest node id (`tests/test_agent.py::test_tools`), `::notice` for allow-listed
findings, `::warning` for the check's warnings. Standard library only, and it reads the JSON, so it
works with whichever Prefixwise version the Action installed. It never fails the job: the check's
own exit code decides that.

    python tools/action_annotate.py prefixwise-check.json
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

TITLE = "prefixwise check"
MAX_ERRORS = 10  # GitHub shows at most 10 error annotations per step and drops the rest silently


def _data(s: str) -> str:
    return s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _prop(s: str) -> str:
    return _data(s).replace(":", "%3A").replace(",", "%2C")


def _split(scenario: str) -> tuple[str, list[str], str]:
    """A pytest node id as (file, [class..., function], case id): `t.py::TestA::test_x[a::b]`."""
    path, sep, rest = scenario.partition("::")
    if not sep:
        return "", [], ""
    names, bracket, case = rest.partition("[")  # names never hold "[", so a case id may hold "::"
    return path, names.split("::"), (bracket + case) if bracket else ""


def _line(source: str, names: list[str]) -> int | None:
    """The def line of class... then function in `names`, or None unless exactly one matches at each level."""
    try:
        body = ast.parse(source).body
    except SyntaxError:
        return None
    node = None
    for i, name in enumerate(names):
        kinds = (ast.FunctionDef, ast.AsyncFunctionDef) if i == len(names) - 1 else (ast.ClassDef,)
        found = [n for n in body if isinstance(n, kinds) and n.name == name]
        if len(found) != 1:
            return None
        node, body = found[0], found[0].body
    return node.lineno if node else None


def _where(scenario: str, root: Path) -> str:
    """`file=…,line=…,` for a pytest node id whose test is found once in a file inside the workspace,
    else '' (a location is left out rather than guessed)."""
    path, names, _ = _split(scenario)
    if not path or not all(names):
        return ""
    base = root.resolve()
    file = (base / path).resolve()
    if base not in file.parents or not file.is_file():
        return ""
    line = _line(file.read_text(encoding="utf-8", errors="replace"), names)
    if line is None:
        return ""
    return f"file={_prop(file.relative_to(base).as_posix())},line={line},"


def _block(f: dict) -> str:
    if f.get("divergence_role") is None:
        return "no block differed (markers or parameters)"
    idx = "" if f.get("divergence_index") is None else f"[{f['divergence_index']}]"
    return f"first changed block {f['divergence_role']}{idx}"


def annotations(report: dict, root: Path) -> list[str]:
    groups: dict[tuple, list[dict]] = {}
    for f in report.get("findings", []):
        groups.setdefault((f["scenario"], f["cause"], f.get("allowed", False)), []).append(f)
    out = []
    for (scenario, cause, allowed), fs in groups.items():
        f = fs[0]
        turns = ", ".join(str(x["turn"]) for x in fs)
        where = _where(scenario, root)
        case = _split(scenario)[2]
        msg = ((f"case {case}, " if case else "") if where else f"scenario {scenario}, ") \
            + f"turn{'s' if len(fs) > 1 else ''} {turns}: {_block(f)}."
        if f.get("evidence"):
            msg += f" {f['evidence']}."
        if allowed:
            msg += " Allowed by the allow-list."
        elif f.get("fix"):
            msg += f" Fix: {f['fix']}" + (f" ({f['fix_status']})" if f.get("fix_status") else "")
        level = "notice" if allowed else "error"
        out.append(f"::{level} {where}title={_prop(f'{TITLE}: {cause}')}::{_data(msg)}")
    errors = [x for x in out if x.startswith("::error ")]
    if len(errors) > MAX_ERRORS:
        out = [x for x in out if x not in errors[MAX_ERRORS:]]
        out.append(f"::notice title={_prop(TITLE)}::{len(errors) - MAX_ERRORS} more failing findings: see the job summary.")
    out += [f"::warning title={_prop(TITLE)}::{_data(w)}" for w in report.get("warnings", [])]
    return out


def main(argv: list[str]) -> int:
    try:
        report = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        print("\n".join(annotations(report, Path.cwd())))
    except Exception as exc:  # annotations are a convenience: never fail the job over them
        print(f"::warning title={_prop(TITLE)}::{_data(f'no annotations: {exc}')}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
