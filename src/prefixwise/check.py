"""prefixwise check: a CI gate for prompt-cache regressions.

    prefixwise check -- pytest tests/agent_scenarios     # run the agent's scenarios through a mock proxy
    prefixwise check --bodies runs/*.jsonl               # or judge saved trajectories (explain's format)

The costly cache regressions are code changes: a tool list built from a set (its order drifts:
`tool_reserialize`), a timestamp added to the system prompt (`volatile_system`), a `cache_control`
marker moved or dropped (`breakpoint_misplaced`), an earlier tool result re-rendered
(`tool_result_mutation`). They pass every functional test and show up weeks later on the bill.

Within one run, each turn is compared with the previous turn of its own conversation, exactly as in
production, so a regression is a cause inside a single run: nothing is compared with another branch
and no prompt is stored between runs. The mock provider answers with synthetic usage; the gated
causes are decided from the request alone (block hashes, markers), so they do not depend on it.

The mock makes an agent's loop run: a user turn that offers tools is answered with a call to a
tool (the forced one, else the first; never when tool_choice is none), so the agent sends a second
turn (the result), which is the turn the gate judges; the turn after a tool call gets text, however
the agent rendered the result, so the mock never drives a loop. The agent has to accept placeholder
arguments (values by type for the schema's required properties). A
conversation's first response is held for `first_turn_delay` seconds (1.1 by default) so a
per-second timestamp in the prompt changes between the turns; a date or time the fingerprinter's
masks find in a system prompt is reported as a warning, because a per-minute one would not change
inside a fast run.

Findings are keyed (scenario, cause, divergence_role) for the allow-list, so a gate can be adopted
on code with known findings. The scenario is the request's session id (`X-Prefixwise-Session-Id`);
under pytest, the bundled plugin (`prefixwise.pytest_plugin`) names each test's node id to the proxy
so an agent that sends no session id still gets one scenario per test.

The dollar projection is an estimate and says so: with a baseline (`prefixwise export --baseline`,
read from `.prefixwise-baseline.json` when present), affected share of this run's eligible turns
(a turn with a previous turn to reuse: first turns are not eligible) x the baseline's eligible turns
per month on that model x its mean reusable prefix tokens x what a miss costs above a hit per token
(`PriceTable.miss_rate`). Without one, tokens only. Never an invented price.

Exit codes: 0 pass, 2 a gated cause found and not allowed, 1 the run itself failed (the agent
command exited non-zero and nothing was found).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .classifier import NEAR_END, MissCause
from .fingerprint import first_volatile, mask_volatiles_kinds
from .fixes import FIX_ADVICE, FIX_STATUS

DEFAULT_FAIL_ON = ("tool_reserialize", "volatile_system", "breakpoint_misplaced", "tool_result_mutation")
STRICT_EXTRA = ("history_edit", "system_edit", "param_rendered")
CAUSES = tuple(c.value for c in MissCause)
BASELINE_FILE = ".prefixwise-baseline.json"
BASELINE_VERSION = 1
DEFAULT_FIRST_TURN_DELAY = 1.1
MONTH_SECONDS = 30 * 86400
# A turn is eligible when it has a previous turn to reuse: an earlier row of its session on its model, and not
# a first write or model switch (a new conversation in the session, another model). Told by the rows' order,
# not by a cause alone: a first request that read the cache is `none`, yet has no previous turn. judge() keeps
# this in Python; baseline_from_ledger in SQL, the same rule.
_NOT_ELIGIBLE = {"first_write", "model_switch"}


def parse_fail_on(value: str | None, strict: bool = False) -> tuple[str, ...]:
    names = list(DEFAULT_FAIL_ON) if not value else [v.strip() for v in value.split(",") if v.strip()]
    if strict:
        names += [c for c in STRICT_EXTRA if c not in names]
    unknown = [n for n in names if n not in CAUSES]
    if unknown:
        raise ValueError(f"unknown cause(s) in --fail-on: {', '.join(unknown)}; causes: {', '.join(CAUSES)}")
    if "none" in names:
        raise ValueError("--fail-on none: a hit is not a finding")
    return tuple(names)


@dataclass
class Finding:
    scenario: str
    turn: int  # 1-based, within its scenario
    cause: str
    model: str
    provider: str
    divergence_role: str | None
    divergence_index: int | None
    evidence: str | None
    detail: str | None
    request_id: str | None
    reusable_tokens: int  # tokens this turn could have read and did not (the ledger's avoidable tokens)
    allowed: bool = False


@dataclass
class Projection:
    cause: str
    model: str
    affected: int
    eligible: int
    share: float
    tokens_in_run: int = 0  # reusable tokens these turns did not read, in this run
    eligible_turns_per_month: float | None = None
    tokens_per_month: float | None = None
    usd_per_month: float | None = None
    note: str | None = None


@dataclass
class Report:
    fail_on: tuple
    findings: list[Finding] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    projections: list[Projection] = field(default_factory=list)
    requests: int = 0
    scenarios: int = 0
    eligible: int = 0
    eligible_by_model: dict = field(default_factory=dict)
    volatile_scenarios: set = field(default_factory=set)  # scenarios where volatile_system was seen, gated or not
    mock: bool = True
    agent_exit: int | None = None
    reached: int = 0             # rows of this run, failed requests included
    listed: int = 0              # GETs for the provider (GET /v1/models) that reached the mock: no model call
    allow_empty: bool = False    # --allow-empty: a run that judged no request passes
    eligible_by_scenario: dict = field(default_factory=dict)  # {scenario: {cause: its eligible turns}}, all scenarios
    judged_turns_by_scenario: dict = field(default_factory=dict)  # {scenario: [[model, eligible] of each judged turn, in order]}
    not_judged: int = 0          # rows with no verdict: a failed request, or one that could not be read
    unknown: int = 0             # rows whose cause was not determined
    too_short: int = 0           # below_min_prefix on the mock: its 2,000 tokens, not the prompt's size, decided it
    not_gated: dict = field(default_factory=dict)  # avoidable causes outside fail_on: {cause: turns}
    monthly_miss_usd: dict | None = None  # project(): {model: USD a month if every eligible turn missed, or None}

    @property
    def failing(self) -> list[Finding]:
        return [f for f in self.findings if not f.allowed]

    @property
    def nothing_checked(self) -> bool:
        """No request got a verdict, so the gate looked at nothing: not a pass."""
        return not self.requests and not self.allow_empty

    @property
    def exit_code(self) -> int:
        if self.failing:
            return 2
        return 1 if self.agent_exit or self.nothing_checked else 0

    def to_dict(self) -> dict:
        return {"version": 1, "fail_on": list(self.fail_on), "exit_code": self.exit_code,
                "summary": {"requests": self.requests, "scenarios": self.scenarios, "eligible_turns": self.eligible,
                            "eligible_turns_by_model": self.eligible_by_model, "findings": len(self.findings),
                            "allowed": sum(f.allowed for f in self.findings), "agent_exit": self.agent_exit,
                            "mock": self.mock, "nothing_checked": self.nothing_checked,
                            "eligible_turns_by_scenario": self.eligible_by_scenario,
                            "judged_turns_by_scenario": self.judged_turns_by_scenario,
                            "avoidable_not_gated": self.not_gated,
                            "refused": self.reached - self.requests - self.not_judged},  # by the mock: they left no row
                "first": first_change(self), "monthly_miss_usd": self.monthly_miss_usd,
                "findings": [{**asdict(f), **_fix(f)} for f in self.findings], "warnings": list(self.warnings),
                "projections": [asdict(p) for p in self.projections]}


# -- the allow-list ----------------------------------------------------------------------

def load_allow(path: str | Path) -> list[dict]:
    """JSON array or JSONL of {"scenario", "cause", "divergence_role"}; a missing key or "*" matches any."""
    try:
        text = Path(path).read_text()
    except OSError as exc:
        raise ValueError(f"cannot read the allow-list {path}: {exc.strerror or exc}") from None
    if not text.strip():
        return []
    try:
        data = json.loads(text)
    except ValueError:
        try:
            data = [json.loads(line) for line in text.splitlines() if line.strip()]
        except ValueError as exc:
            raise ValueError(f"{path} is not JSON or JSON Lines ({exc})") from None
    items = data if isinstance(data, list) else [data]
    for it in items:
        if not isinstance(it, dict) or not isinstance(it.get("cause", "*"), str):
            raise ValueError(f"{path}: each allow entry is an object with scenario, cause, divergence_role")
    return items


def allowed(f: Finding, allow: list[dict]) -> bool:
    def match(key, value):
        want = entry.get(key, "*")
        return want in ("*", None) or want == value
    for entry in allow:
        if match("scenario", f.scenario) and match("cause", f.cause) and match("divergence_role", f.divergence_role):
            return True
    return False


# -- judging rows ------------------------------------------------------------------------

ROW_COLUMNS = ("session_id", "model", "provider", "cause", "status", "prompt_tokens", "cached_tokens",
               "avoidable_tokens", "divergence_role", "divergence_index", "evidence", "detail", "request_id",
               "error")


def rows_since(ledger, since: float) -> list[dict]:
    with ledger.reader() as conn:
        cur = conn.execute(f"SELECT {', '.join(ROW_COLUMNS)} FROM entries WHERE recorded_at >= ? ORDER BY id",
                           (since,))
        return [dict(zip(ROW_COLUMNS, r)) for r in cur]


def judge(rows: list[dict], fail_on: tuple, allow: list[dict] | None = None, mock: bool = True,
          allow_empty: bool = False, reached: int | None = None, listed: int = 0) -> Report:
    """Rows of one run (the ledger's columns), in order, to a report: findings for the gated causes,
    eligible turns per model (a turn with a previous turn to reuse), scenarios and requests.
    reached: how many model-call requests the mock received, when the caller counted them (a request
    the mock refused, such as one to a path it does not serve, leaves no row). listed: how many GETs for the
    provider (GET /v1/models) it received, which are no model call."""
    rep = Report(fail_on=fail_on, mock=mock, reached=max(len(rows), reached or 0), allow_empty=allow_empty,
                 listed=listed)
    turns: dict[str, int] = {}
    seen: set = set()  # (scenario, model) of the rows with a verdict so far: a later one has a previous turn
    for r in rows:
        scenario = str(r.get("session_id") or "default")
        turns[scenario] = turns.get(scenario, 0) + 1
        causes = rep.eligible_by_scenario.setdefault(scenario, {})
        models = rep.judged_turns_by_scenario.setdefault(scenario, [])
        if (r.get("status") or 200) >= 400 or r.get("cause") is None:
            rep.not_judged += 1
            continue  # no verdict: a failed request
        rep.requests += 1
        rep.unknown += r["cause"] == "unknown"
        rep.too_short += mock and r["cause"] == "below_min_prefix"
        model = str(r.get("model") or "unknown")
        lane = (scenario, model)
        eligible = lane in seen and r["cause"] not in _NOT_ELIGIBLE
        models.append([model, eligible])
        if eligible:
            rep.eligible += 1
            rep.eligible_by_model[model] = rep.eligible_by_model.get(model, 0) + 1
            causes[r["cause"]] = causes.get(r["cause"], 0) + 1
        seen.add(lane)
        if r["cause"] == "volatile_system":
            rep.volatile_scenarios.add(scenario)
        if r["cause"] in fail_on:
            f = Finding(scenario=scenario, turn=turns[scenario], cause=r["cause"], model=model,
                        provider=str(r.get("provider") or "unknown"), divergence_role=r.get("divergence_role"),
                        divergence_index=r.get("divergence_index"), evidence=r.get("evidence"),
                        detail=r.get("detail"), request_id=r.get("request_id"),
                        reusable_tokens=int(r.get("avoidable_tokens") or 0))
            f.allowed = allowed(f, allow or [])
            rep.findings.append(f)
        elif r.get("avoidable_tokens"):
            rep.not_gated[r["cause"]] = rep.not_gated.get(r["cause"], 0) + 1
    unread = sum(1 for r in rows if r.get("error") == "not_recorded")
    if unread:
        rep.warnings.append(
            f"{unread} request{'' if unread == 1 else 's'} could not be read by Prefixwise and "
            f"{'was' if unread == 1 else 'were'} not judged (recorded as not_recorded): this gate says nothing "
            "about them. Please report the request shape.")
    rep.scenarios = len(turns)
    if not rep.requests:
        if rep.reached:
            what = (f"{rep.reached} request{'' if rep.reached == 1 else 's'} reached Prefixwise and none got a "
                    "verdict (each was refused, failed or could not be read: the mock serves /v1/messages, "
                    "/v1/chat/completions and /v1/responses)")
        elif mock and rep.listed:
            what = (f"{rep.listed} GET request{'' if rep.listed == 1 else 's'} (such as GET /v1/models) reached the "
                    "mock and no model call did. The mock has no model list (it answers 404 there): an agent that "
                    "lists models before its first call, and stops when it cannot, is not checked. The mock judges "
                    "POST /v1/messages, /v1/chat/completions and /v1/responses")
        elif mock:
            what = ("no request reached the mock. The command gets the mock's address in ANTHROPIC_BASE_URL and "
                    "OPENAI_BASE_URL: an agent with its base URL written into the code, or one that never made a "
                    "model call, is not checked")
        else:
            what = "the files hold no request"
        rep.warnings.append(
            f"{what}, so this gate checked nothing"
            + (" (allowed by --allow-empty)." if allow_empty else
               ". That is not a pass: exit 1. If a run with no requests is expected, pass --allow-empty."))
    if rep.requests and not rep.eligible:
        rep.warnings.append(
            "0 cache-eligible multi-turn sequences observed: every conversation had one turn, so "
            "tool_reserialize, volatile_system and breakpoint_misplaced could not show. The mock answers a "
            "turn that offers tools with a tool call; does the agent run its loop, and does each scenario "
            "keep one session id (X-Prefixwise-Session-Id, or the pytest plugin)?")
    return rep


# -- the baseline and the projection -----------------------------------------------------

def baseline_from_ledger(ledger, since: float | None = None, now: float | None = None) -> dict:
    """Per model: turns per month, eligible turns per month (those with a previous turn to reuse)
    and the mean reusable prefix tokens of an eligible turn (what it read, or could have), scaled
    from the ledger's span to 30 days. Counts and means only: no ids, no text."""
    where, args = " WHERE status < 400 AND cause IS NOT NULL", []
    if since is not None:
        where, args = where + " AND recorded_at >= ?", [since]
    with ledger.reader() as conn:
        span = conn.execute(f"SELECT MIN(recorded_at), MAX(recorded_at) FROM entries{where}", args).fetchone()
        # (_NOT_ELIGIBLE, in SQL: an earlier row of the session on the model, and not a first write or switch)
        rows = conn.execute(
            "SELECT model, provider, COUNT(*), SUM(eligible),"
            " SUM(CASE WHEN eligible THEN COALESCE(cached_tokens, 0) + COALESCE(avoidable_tokens, 0) ELSE 0 END)"
            " FROM (SELECT model, provider, cached_tokens, avoidable_tokens,"
            "  (cause NOT IN ('first_write', 'model_switch')"
            "   AND ROW_NUMBER() OVER (PARTITION BY session_id, model ORDER BY id) > 1) AS eligible"
            f"  FROM entries{where}) GROUP BY model, provider ORDER BY COUNT(*) DESC", args).fetchall()
    first, last = span if span else (None, None)
    seconds = max((last or 0) - (first or 0), 86400.0)  # a ledger shorter than a day is scaled as a day
    scale = MONTH_SECONDS / seconds
    models: dict[str, dict] = {}
    for model, provider, n, eligible, reusable in rows:
        if model in models:  # the same model under two providers: the busier one names the provider
            m = models[model]
            m["turns_per_month"] += round(n * scale, 1)
            m["eligible_turns_per_month"] += round((eligible or 0) * scale, 1)
            m["_eligible"] += eligible or 0
            m["_reusable"] += reusable or 0
        else:
            models[model] = {"provider": provider, "turns_per_month": round(n * scale, 1),
                             "eligible_turns_per_month": round((eligible or 0) * scale, 1),
                             "_eligible": eligible or 0, "_reusable": reusable or 0}
    for m in models.values():
        m["mean_reusable_tokens"] = round(m.pop("_reusable") / m["_eligible"], 1) if m["_eligible"] else 0.0
        m.pop("_eligible")
    return {"version": BASELINE_VERSION, "generated_at": now if now is not None else time.time(),
            "window_days": round(seconds / 86400, 2), "models": models}


def load_baseline(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or data.get("version") != BASELINE_VERSION or not isinstance(data.get("models"), dict):
        raise ValueError(f"{path}: not a prefixwise baseline (version {BASELINE_VERSION}; prefixwise export --baseline)")
    for model, m in data["models"].items():
        if not isinstance(m, dict) or not all(isinstance(m.get(k), (int, float)) and not isinstance(m.get(k), bool)
                                               for k in ("turns_per_month", "eligible_turns_per_month", "mean_reusable_tokens")):
            raise ValueError(f"{path}: model {model!r} needs numeric turns_per_month, eligible_turns_per_month, "
                             "mean_reusable_tokens")
    return data


def project(rep: Report, baseline: dict | None, prices=None) -> None:
    """One projection per (cause, model) with findings not allowed. Share = affected eligible turns /
    eligible turns on that model in this run (first turns excluded from both)."""
    if baseline is not None:
        rep.monthly_miss_usd = {m: _monthly_miss(m, b, prices) for m, b in baseline.get("models", {}).items()}
    groups: dict[tuple[str, str], list[Finding]] = {}
    for f in rep.failing:
        groups.setdefault((f.cause, f.model), []).append(f)
    for (cause, model), fs in sorted(groups.items()):
        affected, eligible = len(fs), rep.eligible_by_model.get(model, 0)
        share = affected / eligible if eligible else 0.0
        p = Projection(cause=cause, model=model, affected=affected, eligible=eligible, share=share,
                       tokens_in_run=sum(f.reusable_tokens for f in fs))
        base = (baseline or {}).get("models", {}).get(model) if baseline else None
        if baseline is None:
            p.note = "no baseline: tokens only (prefixwise export --baseline on a production ledger)"
        elif base is None:
            p.note = f"the baseline has no turns on {model}: tokens only"
        else:
            p.eligible_turns_per_month = float(base.get("eligible_turns_per_month") or 0)
            mean = float(base.get("mean_reusable_tokens") or 0)
            p.tokens_per_month = share * p.eligible_turns_per_month * mean
            if (monthly := rep.monthly_miss_usd[model]) is None:
                p.note = (f"no price for {model}: tokens only" if p.eligible_turns_per_month and mean else
                          f"the baseline has no eligible turns on {model}: tokens only")
            else:
                p.usd_per_month = share * monthly
        rep.projections.append(p)


def _monthly_miss(model: str, base: dict, prices) -> float | None:
    """What a month of the baseline's eligible turns on a model would cost above a hit if every one missed.
    None without a price, or without such turns: a baseline that saw none says nothing of what they cost."""
    tokens = float(base.get("eligible_turns_per_month") or 0) * float(base.get("mean_reusable_tokens") or 0)
    rate = prices.miss_rate(model, base.get("provider"), int(base["mean_reusable_tokens"])) if prices is not None and tokens else None
    return None if rate is None else tokens * rate


# -- what to change first ----------------------------------------------------------------

def gaps(rep: Report) -> list[str]:
    """What this run cannot tell, a sentence each. Empty when it ran to its end and every request was judged."""
    out = []
    if rep.agent_exit:
        out.append(f"The command exited {rep.agent_exit}, so some scenarios may not have run to the end.")
    if not rep.requests:
        return [*out, "No request got a verdict."]
    if n := rep.not_judged:
        out.append(f"{n} request{'' if n == 1 else 's'} failed or could not be read, and "
                   f"{'was' if n == 1 else 'were'} not judged.")
    if n := rep.unknown:
        out.append(f"The cause was not determined for {n} request{'' if n == 1 else 's'}.")
    if n := rep.too_short:
        out.append(f"{n} request{'' if n == 1 else 's'} could not be tested: the mock reports 2,000 prompt tokens "
                   "whatever was sent, and the model caches only longer prompts.")
    if not rep.eligible:
        out.append("Every conversation had one turn, so none had anything to reuse yet.")
    return out


def first_change(rep: Report) -> dict:
    """next_step.first_change for a check: the one finding to fix first. Its statuses are next_step's (never
    `test`); its fields count turns and projected dollars, not next_step's requests and tokens: the mock's token
    counts are placeholders (2,000 a request), so nothing is ranked or priced from them. Ranked by the dollars when
    every cause has them, else by turns. Allowed findings are left out."""
    from .findings import CAUSE_PLAIN
    from .next_step import CHANGE, FIX_PLAIN, NONE_NEEDED, NOT_DETERMINED, evidence_line

    missing = gaps(rep)
    causes: dict[str, list[Finding]] = {}
    for f in rep.failing:
        causes.setdefault(f.cause, []).append(f)
    if not causes:
        return {"status": NOT_DETERMINED if missing else NONE_NEEDED, "gaps": missing}
    usd = {}
    for cause in causes:
        parts = [p.usd_per_month for p in rep.projections if p.cause == cause]
        usd[cause] = sum(parts) if parts and None not in parts else None
    priced = None not in usd.values()
    cause = max(causes, key=lambda c: (usd[c] if priced else 0, len(causes[c])))
    fs, advice = causes[cause], FIX_ADVICE.get(cause, {})
    f = fs[0]
    first = {"status": CHANGE, "gaps": missing, "others": len(causes) - 1, "cause": cause,
             "what": CAUSE_PLAIN.get(cause, cause), "turns": len(fs), "scenarios": len({x.scenario for x in fs}),
             "usd_per_month": usd[cause], "fix": FIX_PLAIN.get(cause) or advice.get("fix"),
             "proxy_fix": advice.get("toggle"), "fix_status": _fix(f)["fix_status"],
             "example": {"scenario": f.scenario, "turn": f.turn, "first_changed": _changed(f)}}
    return {**first, "evidence": evidence_line(first)}


# -- the system-prompt date warning ------------------------------------------------------

class VolatileWatch:
    """Installed as the proxy's request observer: notes, per scenario, whether a system block holds
    a date, a time or a file path (the fingerprinter's kinds). The text is looked at and dropped."""

    def __init__(self):
        self.seen: dict[str, set[str]] = {}
        self.near_end: dict[str, bool] = {}  # every date and time seen sits near the end of its system prompt

    def __call__(self, provider: str, session_id: str, raw_blocks: list) -> None:
        kinds = set()
        before, first, size = 0, None, 0  # characters: of the system blocks so far, to the first date or time, in all
        for role, value in raw_blocks:
            if role not in ("system", "system_dynamic"):
                continue
            # A string is the prompt itself; anything else is looked at as JSON, where a line break
            # is an escape (the masks need telling: a Windows path holds backslash-t and -r too).
            plain = isinstance(value, str)
            text = value if plain else json.dumps(value, ensure_ascii=False)
            found = mask_volatiles_kinds(text, json_text=not plain)[1]
            kinds.update(k for k in found if k in ("date", "time", "path"))
            at = first_volatile(text, json_text=not plain)[1] if first is None and text else -1
            if at >= 0:
                first = before + len(text) * at / 1000
            before += len(text)
            size = before
        if kinds:
            self.seen.setdefault(str(session_id), set()).update(kinds)
            if first is not None:
                sid = str(session_id)
                self.near_end[sid] = self.near_end.get(sid, True) and first >= NEAR_END * size

    def warnings(self, rep: Report) -> list[str]:
        out = []
        for scenario, kinds in sorted(self.seen.items()):
            if scenario in rep.volatile_scenarios:  # it did change: a finding (or not gated), not a warning
                continue
            what = " and ".join(sorted(kinds))
            near = self.near_end.get(scenario, False) and "path" not in kinds
            # Once per day suits a date; a time alone changes within the day, so it can only move.
            once = "set it once per day, or " if "date" in kinds else ""
            move = (f"It is already near the end of the system prompt: {once}move it to the latest user message"
                    if near else "Move it to the end of the prompt")
            out.append(f"scenario={scenario}: a {what} is in the system prompt. It did not change within this "
                       "run, so no volatile_system was found; one that changes by the minute or the day would "
                       "cost a cache miss per change in production (every turn, with a per-second one). "
                       f"{move}; if it is fixed text (a cutoff date), ignore this.")
        return out


# -- rendering ---------------------------------------------------------------------------

def _usd(x: float) -> str:
    return f"${x:,.0f}" if x >= 100 else f"${x:,.2f}"


def _fix(f: Finding) -> dict:
    """The fix `render` prints for a finding's cause, and its status (proven, ...) when Prefixwise can apply it."""
    advice = FIX_ADVICE.get(f.cause, {})
    return {"fix": advice.get("fix"), "fix_status": FIX_STATUS.get(advice.get("toggle") or "", {}).get("status")}


def _changed(f: Finding) -> str | None:
    if f.divergence_role is None:
        return None
    return f.divergence_role + ("" if f.divergence_index is None else f"[{f.divergence_index}]")


def _block(f: Finding) -> str:
    changed = _changed(f)
    return f"first changed block: {changed}" if changed else "no block differed (markers or parameters)"


def render(rep: Report) -> str:
    lines = []
    for f in rep.findings:
        tag = "ALLOW" if f.allowed else "FAIL "
        lines.append(f"{tag} {f.cause}  scenario={f.scenario}  turn={f.turn}  {_block(f)}")
        if f.evidence:
            lines.append(f"      {f.evidence}")
        fix = _fix(f)
        if fix["fix"] and not f.allowed:
            lines.append(f"      fix: {fix['fix']}" + (f" [{fix['fix_status']}]" if fix["fix_status"] else ""))
    for p in rep.projections:
        head = (f"{p.cause} on {p.model}: {p.affected} of {p.eligible} eligible turns in this run "
                f"({p.share:.0%})")
        if p.usd_per_month is not None:
            lines.append(f"projected: ~{_usd(p.usd_per_month)}/month, an estimate: {head}; baseline "
                         f"{p.eligible_turns_per_month:,.0f} eligible turns/month, "
                         f"{p.tokens_per_month:,.0f} reusable tokens/month missed")
        elif p.tokens_per_month is not None:
            lines.append(f"projected: ~{p.tokens_per_month:,.0f} reusable tokens/month missed, an estimate: {head}; "
                         f"{p.note}")
        else:
            lines.append(f"affected: {head}; {p.tokens_in_run:,} reusable tokens not read in this run; {p.note}")
    for w in rep.warnings:
        lines.append(f"WARN {w}")
    n, a = len(rep.findings), sum(f.allowed for f in rep.findings)
    mock = " (mock usage: token counts are synthetic; the causes are real)" if rep.mock and rep.requests else ""
    tail = (f"{n} finding{'s' if n != 1 else ''}" + (f" ({a} allowed)" if a else "")
            + f" in {rep.scenarios} scenario{'s' if rep.scenarios != 1 else ''}, {rep.eligible} eligible of "
            f"{rep.requests} requests{mock}")
    if rep.agent_exit:
        tail += f"; the command exited {rep.agent_exit}"
    verdict = {0: "PASS", 1: "RUN FAILED" if rep.agent_exit else "NOTHING CHECKED", 2: "FAIL"}[rep.exit_code]
    lines.append(f"{verdict}: {tail}")
    return "\n".join(lines)


# -- saved trajectories ------------------------------------------------------------------

def rows_from_bodies(files: list[str], provider: str | None = None) -> list[dict]:
    """explain's records (bare request bodies, or {"request", "usage", "session_id", ...}) as rows
    judge() reads: one scenario per session id (the file's name when a file has none). Avoidable tokens
    as the ledger counts them (ledger.avoidable_for_turn): on waste, what the previous turn of the session
    on the model sent that this one did not read, so what a turn appended is never counted, capped as the
    collector caps it (ledger.held_for_turn) at what that turn left in the cache where that is known."""
    from types import SimpleNamespace

    from .explain import explain_session, load_turns
    from .ledger import avoidable_for_turn, held_for_turn
    from .pricing import breakdown

    rows = []
    for path in files:
        turns = load_turns(path)
        for t in turns:
            if t.session_id == "default":
                t.session_id = Path(path).name
        prev_prompt: dict[tuple, int] = {}  # (session, model) -> the previous turn's prompt tokens
        prev_turn: dict[tuple, SimpleNamespace] = {}  # what held_for_turn reads of that turn
        for t, ex in zip(turns, explain_session(turns, provider)):
            lane = (t.session_id, str(t.body.get("model", "unknown")))
            prompt, cached = ex.prompt_tokens or 0, ex.cached_tokens or 0
            held = held_for_turn(prev_turn.get(lane), ex.cause, cached)
            avoidable = avoidable_for_turn(ex.legit, prompt, cached, prev_prompt.get(lane), held)
            prev_prompt[lane] = prompt
            written = breakdown(ex.provider, t.usage).writes if t.usage is not None else 0
            prev_turn[lane] = SimpleNamespace(provider=ex.provider, cached_tokens=cached, cache_written=written)
            rows.append({"session_id": t.session_id, "model": str(t.body.get("model", "unknown")),
                         "provider": ex.provider, "cause": ex.cause, "status": 200,
                         "prompt_tokens": prompt, "cached_tokens": cached, "avoidable_tokens": avoidable,
                         "divergence_role": (ex.divergence or {}).get("role"),
                         "divergence_index": (ex.divergence or {}).get("index"),
                         "evidence": ex.evidence, "detail": ex.detail, "request_id": None})
    return rows



__all__ = ["DEFAULT_FAIL_ON", "STRICT_EXTRA", "BASELINE_FILE", "Finding", "Projection", "Report", "VolatileWatch",
           "parse_fail_on", "load_allow", "allowed", "rows_since", "judge", "baseline_from_ledger", "load_baseline",
           "project", "render", "rows_from_bodies"]
