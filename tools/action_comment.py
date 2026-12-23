#!/usr/bin/env python3
"""The Action's one pull request comment, from `prefixwise check --json-file` reports (action.yml).

    python tools/action_comment.py after.json [before.json]

Writes the verdict to the job summary and, on a pull request, to one comment that later runs update in place.
Dollars are the check's monthly projection from a production baseline and nothing else: the mock reports the same
2,000 tokens for every request, so a cost taken from the run itself would be invented. Standard library only, and it
never fails the job: the check's own exit code decides that.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from collections import Counter
from math import fsum
from pathlib import Path

from action_annotate import TITLE, _data, _prop

# shortcut: one comment per pull request, so two jobs that both run the Action overwrite each other's; put the job's
# name in the marker when someone runs two.
MARKER = "<!-- prefixwise check -->"
BOT = "github-actions[bot]"  # whose comments github.token writes; anyone can type the marker
# (not the job summary: the command's own output is in it)
UPLOADED = ("Prefixwise uploaded nothing: the scenarios ran against a mock on this runner. This comment and the "
            "annotations hold causes, counts and scenario names, never prompt text.")


def _code(s) -> str:
    """A name from the report as a code span: no markdown, mention or HTML in it is live."""
    return "`" + " ".join(str(s).replace("`", "'").split())[:200] + "`"


def _n(n: int, what: str) -> str:
    return f"{n:,} {what}{'' if n == 1 else 's'}"


def _usd(x: float) -> str:
    return "$0" if x == 0 else "under $0.01" if x < 0.01 else f"${x:,.2f}" if x < 100 else f"${x:,.0f}"


def _monthly(rep: dict, rates: dict) -> dict:
    """{model: projected USD a month}: the share of the run's eligible turns with a finding, at a month's cost."""
    n = Counter(f["model"] for f in rep["findings"])
    return {m: n[m] / turns * rates[m] for m, turns in rep["summary"]["eligible_turns_by_model"].items()}


def _unpriced(rep: dict, rates: dict) -> set:
    return {m for m in rep["summary"]["eligible_turns_by_model"] if rates.get(m) is None}


def _hides(cause: str, here: dict, other: dict) -> bool:
    """Whether `cause` could be in a scenario's turns `here` without showing: a turn has one cause, so another cause
    on more of them than in the `other` run may stand in front of it."""
    return any(n > other.get(c, 0) for c, n in here.items() if c not in (cause, "none"))


def compare(before: dict, after: dict) -> dict:
    """What an earlier run says about this one: `worse` (causes on more turns than the scenario's own growth can
    explain), `unsure` (a cause on more turns, and whether the change did it cannot be told), the state of the
    earlier run's fix, the cost table, and `why` something could not be compared."""
    b, a = before["summary"], after["summary"]
    was, now = b["eligible_turns_by_scenario"], a["eligible_turns_by_scenario"]  # {scenario: {cause: turns}}
    size = lambda causes: sum(causes.values())  # noqa: E731
    worse, unsure = set(), False
    refused = b["refused"] != a["refused"]  # one run may have stopped early; the same number in both says nothing changed
    complete = not (before["first"]["gaps"] or after["first"]["gaps"] or refused)
    for (scenario, cause), n in Counter((f["scenario"], f["cause"]) for f in after["findings"] if not f["allowed"]).items():
        x, y = was.get(scenario), now[scenario]
        more = n - (x or {}).get(cause, 0)
        if x is not None and complete and more > max(0, size(y) - size(x)) and not _hides(cause, x, y):
            worse.add(cause)
        elif more > 0:
            unsure = True

    why = [f"Earlier run: {g}" for g in before["first"]["gaps"]]
    if refused:
        why.append(f"Requests the mock refused: {b['refused']} in the earlier run, {a['refused']} in this one.")
    if apart := len(was.keys() ^ now.keys()):
        why.append(f"{_n(apart, 'scenario')} {'is' if apart == 1 else 'are'} in only one of the two runs.")
    elif b["judged_turns_by_scenario"] != a["judged_turns_by_scenario"]:  # in order: AABB and BBAA have the same counts
        why.append("The two runs did not have the same turns on the same models in the same order in every scenario.")
    else:
        rest = [{s: {c: n for c, n in x.items() if c != "none" and c not in after["fail_on"]} for s, x in run.items()}
                for run in (was, now)]
        if rest[0] != rest[1]:
            why.append("Different turns missed for causes this check does not judge. A turn has one cause, so one of "
                       "those can hide another.")

    first = before["first"]
    if first["status"] != "change":
        state = "The earlier run named nothing to change, so there is no fix to check."
    else:
        cause = first["cause"]
        old, new = (sum(x.get(cause, 0) for x in run.values()) for run in (was, now))
        gone = not (after["first"]["gaps"] or refused) and all(
            s in now and size(now[s]) >= size(x) and not _hides(cause, now[s], x) for s, x in was.items() if x.get(cause))
        if new:
            state = f"Still there: {_code(cause)}, on {_n(old, 'turn')} before, {new:,} now."
        elif gone:
            state = (f"Not in this run: {_code(cause)}, on {_n(old, 'turn')} before, none now. That is what a working "
                     "fix looks like. It does not prove the two runs did the same work.")
        else:
            state = (f"Not determined: {_code(cause)} was on {_n(old, 'turn')} before. This run does not show it and "
                     "cannot rule it out.")

    table, rates = [], after["monthly_miss_usd"]
    if rates is not None:
        why += [f"Dollars for {_code(m)}, in the earlier run: the baseline has no turns or no price for it."
                for m in sorted(_unpriced(before, rates) - _unpriced(after, rates))]
        whole = complete and not (why or a["avoidable_not_gated"] or b["avoidable_not_gated"] or _unpriced(after, rates))
        if whole and (before["findings"] or after["findings"]):
            x, y = _monthly(before, rates), _monthly(after, rates)
            rows = [(_code(m), x[m], y[m]) for m in sorted(x)]
            if len(rows) > 1:
                rows.append(("Total", fsum(x.values()), fsum(y.values())))  # fsum: the same total in any order
            for name, p, q in rows:
                sign = "" if p == q else "+" if q > p else "-"
                table.append(f"| {name} | {_usd(p)} | {_usd(q)} | {sign}{_usd(abs(q - p))} |")
    return {"worse": sorted(worse), "unsure": unsure, "state": state, "table": table, "why": why}


def _title(after: dict, c: dict | None) -> str:
    failing = any(not f["allowed"] for f in after["findings"])
    if c and c["worse"]:
        return f"regression, {', '.join(map(_code, c['worse']))} {'is' if len(c['worse']) == 1 else 'are'} new or on more turns"
    if failing and (c is None or c["unsure"]):
        return "avoidable cost found, not determined whether this change added it"
    if after["first"]["gaps"]:
        return "not determined"
    if failing:
        return "no regression, what was found was there before"
    if after["findings"]:
        return "every finding is on the allow-list"
    return "no regression found in the causes this check judges"


def _foot(commit: str) -> str:
    return f"<sub>{UPLOADED}{commit}</sub>"


def body(after: dict, c: dict | None, why: list[str], commit: str) -> str:
    """The comment. `c`: compare()'s answer, or None with the reason in `why`. `commit`: a sentence, or ""."""
    first, s, rates = after["first"], after["summary"], after["monthly_miss_usd"]
    out = [MARKER, f"### Prefixwise: {_title(after, c)}", "", "#### What to change first"]
    unknown = list(first["gaps"]) + (c["why"] if c else why)
    if first["status"] == "change":
        e = first["example"]
        usd = first["usd_per_month"]
        out += [f"**{first['fix'] or 'No fix is recorded for this cause.'}**", "",
                f"- Why: {first['what']}, on {_n(first['turns'], 'turn')} in {_n(first['scenarios'], 'scenario')}: "
                f"{_code(e['scenario'])}, turn {e['turn']}"
                + (f", first changed block {_code(e['first_changed'])}" if e["first_changed"] else ""),
                "- Projected cost of this cause: "
                + ("-" if usd is None else f"about {_usd(usd)} a month, an estimate from your production baseline"),
                f"- Evidence for the fix: {first['evidence']}"]
        if first["others"]:
            out.append(f"- {_n(first['others'], 'other cause')} found: see the annotations.")
    elif first["status"] == "none_needed":
        out.append("Nothing, in the causes this check judges.")
    else:
        out.append("Not determined: this run cannot rule avoidable cost out.")
    if c and c["table"]:
        out += ["", "#### Avoidable cost, projected per month (estimate)", "| model | before | after | change |",
                "|---|--:|--:|--:|", *c["table"], "",
                "The share of these scenarios' turns with a finding, at your production baseline's turns, prompt size and "
                "list prices." + (f" {_n(s['allowed'], 'finding')} on the allow-list included." if s["allowed"] else "")]
    out += ["", "#### Compare after fix",
            c["state"] if c else "No comparison. Save this check's JSON from the base branch and pass it as `before`."]
    if rates is None:
        unknown.append("Dollars: there is no production baseline (`prefixwise export --baseline`). The mock's own token "
                       "counts are placeholders, so no cost is taken from them.")
    else:
        unknown += [f"Dollars for {_code(m)}: the baseline has no turns or no price for it."
                    for m in sorted(_unpriced(after, rates))]
    unknown += [f"{_code(cause)} on {_n(n, 'turn')}: avoidable, and not a cause this check judges."
                for cause, n in s["avoidable_not_gated"].items()]
    unknown.append("Your actual bill, response times and whether the answers were right: this check does not measure them.")
    return "\n".join([*out, "", "#### Not determined", *(f"- {u}" for u in unknown), "", _foot(commit), ""])


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _api(method: str, path: str, payload: dict | None = None):
    req = urllib.request.Request(
        f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}/issues/{path}", method=method,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {os.environ['COMMENT_TOKEN']}", "Accept": "application/vnd.github+json",
                 "Content-Type": "application/json", "User-Agent": "prefixwise-action"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


def post(number: int, text: str) -> None:
    """Update the Action's comment on the pull request, or make it."""
    page, found = 1, None
    while found is None:
        comments = _api("GET", f"{number}/comments?per_page=100&page={page}")
        found = next((x["id"] for x in comments if x["user"] and x["user"]["login"] == BOT
                      and (x["body"] or "").startswith(MARKER)), None)
        if len(comments) < 100:
            break
        page += 1
    if found is None:
        _api("POST", f"{number}/comments", {"body": text})
    else:
        _api("PATCH", f"comments/{found}", {"body": text})


def main(argv: list[str]) -> int:
    say = lambda text: print(f"::notice title={_prop(TITLE)}::{_data(text)}")  # noqa: E731
    try:
        pr = _load(os.environ["GITHUB_EVENT_PATH"]).get("pull_request")
        commit = f" Commit {pr['head']['sha'][:7]}." if pr else ""
        try:
            after = _load(argv[1])
        except (OSError, ValueError):  # no report: the last commit's verdict must not stay up as this one's
            after = None
        if after is None:
            text = "\n".join([MARKER, "### Prefixwise: not determined", "", "The check wrote no report for this commit: "
                              "see the job log.", "", _foot(commit), ""])
        elif "first" not in after:
            say("no pull request comment: it needs a newer Prefixwise than the one `version` installs.")
            return 0
        else:
            c, why = None, ["Whether this change added it: there is no earlier run to compare with (`before`)."]
            if len(argv) > 2:
                try:
                    c = compare(_load(argv[2]), after)
                except Exception as exc:  # any shape at all may be in that file
                    why = [f"The earlier report could not be compared ({type(exc).__name__}): pass the JSON that "
                           "`prefixwise check --json-file` of this version wrote."]
            text = body(after, c, why, commit)
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write(text + "\n")
        if pr:
            post(pr["number"], text)
    except urllib.error.HTTPError as exc:
        say(f"no pull request comment (GitHub answered {exc.code})"
            + (": the job needs `permissions: pull-requests: write`, and a pull request from a fork never has it"
               if exc.code in (401, 403, 404) else "") + ". The same text is in the job summary.")
    except Exception as exc:  # the comment is a convenience: never fail the job over it
        print(f"::warning title={_prop(TITLE)}::{_data(f'no pull request comment: {type(exc).__name__}: {exc}')}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
