"""`prefixwise report --html FILE`: the report as one self-contained HTML page (#274).

Built from exactly what `report --json` prints (findings, the ledger summary, the per-cause rollup)
plus the turn-by-turn table of the costliest sessions, so the page and the JSON can never disagree.
That JSON is also embedded in the page (`<script type="application/json" id="prefixwise-report">`),
for anyone who wants the numbers back out.

One file, nothing fetched: inline CSS, no JavaScript, no fonts or images from anywhere, so it opens
offline and can be attached to an issue or a chat as it is. Like every other output it holds hashes,
counts, ids and Prefixwise's own words, never prompt text (the ledger has none). Every value from
the ledger is HTML-escaped.
"""

from __future__ import annotations

import html
import json
import time

# Sessions shown turn by turn, the costliest first, and the turns shown for each.
TOP_SESSIONS = 5
MAX_TURNS = 200

_BILL_PARTS = (("cache_read", "cache reads"), ("input", "new input"), ("cache_write", "cache writes"),
               ("output", "output"))


def _e(value) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _int(n) -> str:
    return "-" if n is None else f"{int(n):,}"


def _pct(x) -> str:
    return "-" if x is None else f"{x:.1%}"


def _usd(x) -> str:
    if x is None:
        return "-"
    return f"${x:,.2f}" if abs(x) >= 1 else f"${x:,.4f}"


def _script_json(data) -> str:
    """JSON safe inside a <script> element: <, > and & as \\u003c, \\u003e, \\u0026."""
    text = json.dumps(data, default=str)
    return text.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def report_data(led, since: float | None, prices, limit: int = 20, until: float | None = None) -> dict:
    """What `prefixwise report --json` prints, for the same ledger, window, prices and --limit."""
    from .findings import findings
    from .metrics import ttft_by_cache

    return {"findings": findings(led, since=since, until=until, prices=prices),
            "summary": led.summary(since=since, until=until),
            "by": "cause", "rows": led.rollup("cause", since=since, until=until)[:limit],
            "ttft": ttft_by_cache(led, since, until)}


def _sessions(led, since: float | None, limit: int = TOP_SESSIONS,
              until: float | None = None) -> list[tuple[dict, list[dict]]]:
    """The costliest sessions (avoidable dollars, then avoidable tokens, then cost), each with its turns."""
    rows = [r for r in led.rollup("session_id", since=since, until=until) if r.get("session_id") is not None]
    rows.sort(key=lambda r: (r.get("avoidable_cost") or 0, r.get("avoidable_tokens") or 0, r.get("cost") or 0,
                             r.get("requests") or 0), reverse=True)
    return [(r, [t for t in led.turns(r["session_id"], since=since)
                 if until is None or (t["recorded_at"] is not None and t["recorded_at"] < until)]) for r in rows[:limit]]


def _n(count, word: str) -> str:
    """"1 request", "2 requests"."""
    return f"{_int(count)} {word}{'' if count == 1 else 's'}"


def _tile(label: str, value: str, note: str = "") -> str:
    return (f'<div class="tile"><div class="label">{_e(label)}</div><div class="value">{_e(value)}</div>'
            + (f'<div class="note">{_e(note)}</div>' if note else "") + "</div>")


def _bar(share: float | None, kind: str = "") -> str:
    width = 0.0 if not share else max(0.0, min(1.0, share)) * 100
    return f'<div class="bar {kind}"><span style="width:{width:.1f}%"></span></div>'


def _bound(s: dict) -> tuple[dict, bool]:
    """The upper-bound part of the avoidable tokens, and whether it is all of them, as `render` reads it."""
    bound = s.get("avoidable_upper_bound") or {}
    return bound, bool(bound.get("tokens") and bound["tokens"] >= (s.get("avoidable_tokens") or 0))


def _summary(f: dict, ttft: dict | None = None) -> str:
    from .findings import _priced_note, avoidable_priced, from_to, share_pct

    s = f["summary"]
    bound, whole = _bound(s)
    hit = s.get("cache_hit_rate")
    # The if-fixed share as the text says it (ceiling_line): rounded down, never 100% when it is not, and
    # "up to" when part of the avoidable tokens is an upper bound. No figure when the text gives none.
    pair = from_to(hit, s.get("cache_hit_rate_if_fixed"), 1) if s.get("avoidable_tokens") else None
    tiles = [_tile("Requests", _int(s.get("requests")),
                   f"{_int(s['requests_failed'])} failed" if s.get("requests_failed") else ""),
             _tile("Cache hit rate", pair[0] if pair else ("-" if hit is None else share_pct(hit, 1)),
                   f"{'up to ' if bound.get('requests') else ''}{pair[1]} with the fixes below" if pair else ""),
             _tile("Prompt tokens", _int(s.get("prompt_tokens")), "cache reads unknown" if f.get("usage_only") and hit is None
                   else f"{_int(s.get('cached_tokens'))} read from the cache"),
             _tile("Avoidable tokens", ("at most " if whole else "") + _int(s.get("avoidable_tokens")),
                   f"{(s.get('avoidable_share') or 0):.1%} of prompt tokens"
                   if s.get("avoidable_share") is not None else "")]
    if s.get("requests_priced"):
        priced = "" if s["requests_priced"] == s.get("requests") else \
            f"{_int(s['requests_priced'])} of {_int(s.get('requests'))} requests priced"
        tiles += [_tile("Cost", _usd(s.get("cost_usd")), priced),
                  _tile("Avoidable cost", ("at most " if whole else "") + _usd(s.get("avoidable_cost_usd")),
                        _priced_note(*(avoidable_priced(f) or (None, None))).strip())]
    if ttft:  # streamed answers' time to first token, hits beside misses (metrics.ttft_by_cache)
        side = "hit" if "hit" in ttft else "miss"
        other = "miss" if side == "hit" else None
        tiles.append(_tile("Time to first token",
                           f"{_int(round(ttft[side]['ms']))} ms",
                           ("median, most of the prompt from the cache" if side == "hit" else
                            "median, most of the prompt not from the cache")
                           + (f"; {_int(round(ttft[other]['ms']))} ms when not" if other in ttft else "")))
    return '<section><div class="tiles">' + "".join(tiles) + "</div></section>"


def _first(first: dict, steps: list, title: str = "What to change first") -> str:
    """The one decision, before any number: the terminal's card (next_step.render_first) in the same words."""
    from . import next_step as n

    out = [f'<section class="first"><h2>{_e(title)}</h2>']
    say = lambda text, cls="": out.append(f'<p{f" class={cls!r}" if cls else ""}>{_e(text)}</p>')  # noqa: E731
    if first["status"] == n.CHANGE:
        say(first["fix"] or "No fix is recorded for this cause: prefixwise report --detail shows the evidence.", "lead")
        say(f"Why: {first['what']} ({n.size_line(first)}).")
        if where := n.where_line(first):
            say(f"Largest one: {where}.", "muted")
        if proxy := n.proxy_line(first):
            say(proxy)
        say(f"Evidence for the fix: {n.evidence_line(first)}", "muted")
        if first["others"]:
            say(f"{first['others']} more avoidable cause{'' if first['others'] == 1 else 's'} below. Change one at a "
                "time, so the rerun tells you which one helped.", "muted")
        if first["gaps"]:
            say("Also not determined: " + " ".join(first["gaps"]), "muted")
    elif first["status"] == n.TEST:
        say("Nothing was wasted. One thing is worth a test:")
        say(first["fix"], "lead")
        say(f"Why: {first['what']}.")
    elif first["status"] == n.NONE_NEEDED:
        say(n.NONE_NEEDED_TEXT, "lead")
        say(n.SCOPE_TEXT, "muted")
    else:
        say("Not determined. No avoidable waste was found, and this report cannot rule it out:", "lead")
        out.append("<ul>" + "".join(f"<li>{_e(g)}</li>" for g in first["gaps"]) + "</ul>")
    if failed := n.failed_line(first):
        say(failed, "muted")
    if steps:
        out.append("<h3>Compare after fix</h3><ol>" + "".join(
            f"<li>{_e(text)}{f'<pre>{_e(command)}</pre>' if command else ''}</li>" for text, command in steps) + "</ol>")
    out.append("</section>")
    return "".join(out)


def _compare(c: dict) -> str:
    """A saved report beside this one, in the terminal's words (next_step.render_compare)."""
    from . import next_step as n

    a, b = c["before"], c["after"]
    out = ['<section class="compare"><h2>Compare after fix</h2>'
           f'<p class="muted">before: {_e(a["label"])} ({_e(n._when(a))})<br>after: {_e(b["label"])} ({_e(n._when(b))})</p>'
           f'<p><b>Workload match: unknown.</b> {_e(c["workload_match"]["why"])} Read these as two reports side by '
           'side.</p><div class="scroll"><table><thead><tr><th></th><th class="n">before</th><th class="n">after</th></tr>'
           "</thead><tbody>"]
    out += [f'<tr><td>{_e(k)}</td><td class="n">{_e(x)}</td><td class="n">{_e(y)}</td></tr>' for k, x, y in n.compare_rows(c)]
    out.append("</tbody></table></div>")
    out += [f"<p>{_e(line)}</p>" for line in n.result_lines(c)]
    out += [f"<p>New in the second report: {_e(x['what'])} ({_e(n._req(x['requests']))}, "
            f"{x['avoidable_tokens']:,.0f} avoidable tokens).</p>" for x in c["new_causes"]]
    out.append("<h3>Before you rely on this</h3><ul>" + "".join(f"<li>{_e(x)}</li>" for x in c["notes"]) + "</ul></section>")
    return "".join(out)


def _bill(f: dict) -> str:
    b = f.get("bill") or {}
    total = b.get("total") or 0
    if not total:
        return ""
    parts = "".join(f'<span class="seg {k}" style="width:{100 * (b.get(k) or 0) / total:.2f}%" '
                    f'title="{_e(name)}: {_usd(b.get(k))}"></span>' for k, name in _BILL_PARTS)
    legend = "".join(f'<li><i class="seg {k}"></i>{_e(name)} <b>{_usd(b.get(k))}</b> '
                     f'({_pct((b.get(k) or 0) / total)})</li>' for k, name in _BILL_PARTS)
    return ('<section><h2>Where the money went</h2><div class="stack">' + parts + "</div>"
            f'<ul class="legend">{legend}</ul><p class="muted">{_n(b.get("requests"), "request")} with a split bill, '
            f"{_usd(total)} in all.</p></section>")


def _no_waste(f: dict) -> str:
    """The sentence `render` says when nothing is avoidable: the text report's own (findings.no_waste_line)."""
    from .findings import no_waste_line

    return no_waste_line(f)


def _waits(f: dict) -> str:
    """What the conversations were waiting on when their cache expired (expiry_waits): the first thing to
    look at among the expected misses, by 0.15.0's report."""
    from .findings import _duration

    waits = f.get("expiry_waits") or []
    if not waits:
        return ""
    out = ['<h3>What the conversation was waiting on when its cache expired</h3><p class="muted">Inferred from '
           "the requests or the session log; the dollars are what was sent again above a cache read.</p>"
           '<table><thead><tr><th>waited on</th><th class="n">requests</th><th class="n">missed $</th>'
           '<th class="n">median wait</th></tr></thead><tbody>']
    for w in waits:
        money = _usd(w.get("missed_usd")) if w.get("missed_usd") else "-"
        if w.get("missed_usd") and w.get("priced") != w.get("requests"):
            money += f' <span class="muted">(on the {_int(w.get("priced"))} priced)</span>'
        gap = w.get("median_gap_seconds")
        out.append(f'<tr><td>{_e(w.get("what"))}</td><td class="n">{_int(w.get("requests"))}</td>'
                   f'<td class="n">{money}</td><td class="n">{"-" if gap is None else _e(_duration(gap))}</td></tr>')
    out.append("</tbody></table>")
    return "".join(out)


def _causes(f: dict, command: str = "serve") -> str:
    from .findings import DETAIL_FIX, _priced_note, expected_details, ranked
    from .fixes import FIX_WHERE

    waste, expected = ranked(f), f.get("expected") or []
    s = f["summary"]
    if not waste and not expected:
        return f"<section><h2>Why the cache missed</h2><p>{_e(_no_waste(f))}</p></section>" if s.get("requests") else ""
    top = max([c.get("avoidable_tokens") or 0 for c in waste] + [1])
    out = ['<section><h2>Why the cache missed</h2>']
    if waste:
        out.append('<p class="muted">Avoidable: a change on the client\'s side broke the cached prefix. '
                   f"Ranked by {'cost' if f['first'].get('ranked_by') == 'cost' else 'the tokens it cost'}.</p>")
        bound, whole = _bound(s)
        if bound.get("requests"):
            part = "All" if whole else f"{_int(bound.get('tokens'))} tokens"
            out.append(f'<p class="muted">({_e(part)} of this, on providers that report no cache writes, is an upper '
                       "bound: it assumes the provider would have kept the whole previous prompt, and one that keeps "
                       "less would have resent part of it anyway.)</p>")
        for c in waste:
            status = c.get("fix_status")
            out.append('<div class="cause">'
                       f'<div class="row"><code>{_e(c["cause"])}</code><span>{_n(c.get("requests"), "request")}, '
                       f'<b>{_int(c.get("avoidable_tokens"))}</b> avoidable tokens, '
                       f'<b>{_usd(c.get("avoidable_cost_usd"))}</b>'
                       f'{_priced_note(c.get("requests_avoidable_priced"), c.get("requests_avoidable"))}</span></div>'
                       + _bar((c.get("avoidable_tokens") or 0) / top, "waste")
                       + f'<p>{_e(c.get("what"))}.</p>'
                       + (f'<p class="fix"><b>Fix</b>: {_e(c.get("fix"))}</p>' if c.get("fix") else "")
                       + (f'<p class="fix">Prefixwise can do it for you: <code>prefixwise {_e(command)} --fix '
                          f'{_e(c["proxy_fix"])}</code>{" (" + _e(status) + ")" if status else ""}</p>'
                          if c.get("proxy_fix") else "")
                       + "".join(f'<p class="detail"><code>{_e(d.get("detail"))}</code> {_n(d.get("requests"), "request")}: '
                                 f'{_e(d.get("what"))}</p>'
                                 # the text report's advice for that detail, in the same words
                                 + (f'<p class="detail fix">For those: {_e(DETAIL_FIX[d["detail"]])}</p>'
                                    if d.get("detail") in DETAIL_FIX else "")
                                 for d in c.get("details") or [] if isinstance(d, dict))
                       + "</div>")
        if any(c.get("proxy_fix") for c in waste):
            out.append(f'<p class="muted">({_e(FIX_WHERE)})</p>')
    else:
        out.append(f"<p>{_e(_no_waste(f))}</p>")
    if expected:
        out.append('<h3>Expected</h3><p class="muted">Misses no client change would have avoided (a first request, '
                   "an expired cache, ...). Counted, never called avoidable.</p><table><thead><tr><th>cause</th>"
                   '<th>what</th><th class="n">requests</th><th class="n">missed tokens</th>'
                   '<th class="n">missed $</th></tr></thead><tbody>')
        for c in expected:
            cost = c.get("missed_cost_usd")
            out.append(f'<tr><td><code>{_e(c["cause"])}</code></td><td>{_e(c.get("what"))}</td>'
                       f'<td class="n">{_int(c.get("requests"))}</td><td class="n">{_int(c.get("missed_tokens"))}</td>'
                       f'<td class="n">{_usd(cost) if cost and cost >= 0.00005 else "-"}</td></tr>')
            # the text report's detail lines and their advice, in the same words
            for line, fix in expected_details(c):
                out.append(f'<tr class="detail"><td></td><td colspan="4">{_e(line)}'
                           + (f'<p class="fix"><b>Fix</b>: {_e(fix)}</p>' if fix else "") + "</td></tr>")
        out.append("</tbody></table>")
    out.append(_waits(f))
    out.append("</section>")
    return "".join(out)


def _turn_row(t: dict, blind: bool) -> str:
    if t.get("status") and t["status"] >= 400:
        return (f'<tr class="failed"><td class="n">{_e(t["turn"])}</td><td colspan="3">failed: '
                f'{_e(t.get("error") or t["status"])}</td><td></td><td></td><td></td><td></td></tr>')
    cause = _e(t.get("cause") or "-") + (f' <span class="muted">({_e(t["detail"])})</span>' if t.get("detail") else "")
    hit = t.get("hit_rate")
    cls = "" if blind or hit is None else (" hit" if hit >= 0.5 else " miss")
    return (f'<tr class="{cls.strip()}"><td class="n">{_e(t["turn"])}</td><td class="n">{_int(t.get("prompt_tokens"))}</td>'
            f'<td class="n">{"?" if blind else _int(t.get("cached_tokens"))}</td>'
            f'<td class="n">{"?" if blind else _pct(hit)}</td><td>{cause}</td>'
            f'<td><code>{_e(t.get("first_changed") or "-")}</code></td>'
            f'<td class="n">{_int(t.get("avoidable_tokens"))}</td><td class="n">{_usd(t.get("cost"))}</td></tr>')


def _session_section(sessions: list[tuple[dict, list[dict]]]) -> str:
    if not sessions:
        return ""
    from .classifier import CACHE_NOT_REPORTED

    out = ['<section><h2>Costliest sessions, turn by turn</h2><p class="muted">"first changed" is the block where '
           "the prompt first differs from the session's previous request on the same model and conversation "
           "(tools, then system, then messages, numbered from 0). One session in the terminal: "
           "<code>prefixwise report --session ID</code>.</p>"]
    for row, turns in sessions:
        shown = turns[:MAX_TURNS]
        missing = {t["turn"] for t in turns if t.get("detail") == "usage_only" and t.get("hit_rate") is None}
        out.append(f'<details open><summary><code>{_e(row["session_id"])}</code> {_n(row.get("requests"), "request")}, '
                   f'{_pct((row.get("cached_tokens") or 0) / row["prompt_tokens"]) if row.get("prompt_tokens") and not missing else "-"} '
                   f'from the cache, {_int(row.get("avoidable_tokens"))} avoidable tokens'
                   + (f', {_usd(row.get("avoidable_cost"))} avoidable' if row.get("priced_requests") else "")
                   + '</summary><div class="scroll"><table><thead><tr><th class="n">turn</th><th class="n">prompt</th>'
                   '<th class="n">cached</th><th class="n">hit</th><th>cause</th><th>first changed</th>'
                   '<th class="n">avoidable</th><th class="n">cost</th></tr></thead><tbody>')
        out += [_turn_row(t, t["turn"] in missing or (t.get("evidence") or "").startswith(CACHE_NOT_REPORTED)) for t in shown]
        out.append("</tbody></table></div>")
        if len(turns) > len(shown):
            out.append(f'<p class="muted">First {len(shown)} of {len(turns)} turns.</p>')
        out.append("</details>")
    out.append("</section>")
    return "".join(out)


_CSS = """
:root{--bg:#fff;--fg:#1d1f24;--muted:#5d6470;--line:#e3e5e9;--card:#f6f7f9;--accent:#2f6fde;--waste:#d0563b;
--hit:#e7f4ea;--miss:#fbe9e5;--read:#3c8d5a;--input:#2f6fde;--write:#c9871f;--output:#7a5cc7;color-scheme:light}
@media (prefers-color-scheme:dark){:root{--bg:#15171b;--fg:#e6e8eb;--muted:#9aa1ad;--line:#2c3038;--card:#1d2026;
--hit:#1d3426;--miss:#3d231e;color-scheme:dark}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 48px}h1{font-size:1.5rem;margin:0 0 4px}
h2{font-size:1.15rem;margin:32px 0 8px}h3{font-size:1rem;margin:20px 0 6px}.muted{color:var(--muted)}
code{font:0.88em ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin-top:20px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.tile .label{color:var(--muted);font-size:.85rem}.tile .value{font-size:1.45rem;font-weight:600}
.tile .note{color:var(--muted);font-size:.82rem}
.stack{display:flex;height:22px;border-radius:6px;overflow:hidden;background:var(--line)}
.seg{display:inline-block;height:100%}.seg.cache_read{background:var(--read)}.seg.input{background:var(--input)}
.seg.cache_write{background:var(--write)}.seg.output{background:var(--output)}
.legend{list-style:none;padding:0;display:flex;flex-wrap:wrap;gap:6px 18px;margin:8px 0}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}
.cause{border:1px solid var(--line);border-radius:8px;padding:10px 14px;margin:10px 0}
.cause .row{display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px}.cause p{margin:6px 0}
.bar{height:6px;background:var(--line);border-radius:3px;margin:6px 0}
.bar span{display:block;height:100%;border-radius:3px;background:var(--accent)}.bar.waste span{background:var(--waste)}
.fix{background:var(--card);border-radius:6px;padding:6px 10px}.detail{margin-left:12px;font-size:.9rem}
.first{border:1px solid var(--line);border-left:4px solid var(--accent);border-radius:8px;padding:4px 18px 10px;
margin-top:20px}.first h2,.compare h2{margin-top:12px}.first p{margin:6px 0}.lead{font-size:1.1rem;font-weight:600}
.first li{margin:6px 0}.first pre{margin:4px 0;white-space:pre-wrap}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.9rem}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}tr.hit td{background:var(--hit)}
tr.miss td{background:var(--miss)}details{margin:10px 0}summary{cursor:pointer;padding:6px 0}
pre{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;overflow-x:auto;
font:12.5px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
"""


def render(led, *, since: float | None = None, since_label: str | None = None, prices=None,
           generated: float | None = None, limit: int = 20, until: float | None = None, until_label: str | None = None,
           command: str = "prefixwise report", before=None) -> str:
    """The page, as text. `command` is the report command for this ledger, for the rerun steps; `before`, a
    (name, findings) pair from a saved report (next_step.load_report), adds the comparison."""
    from . import __version__
    from .findings import render as render_text

    data = report_data(led, since, prices, limit, until)
    f = data["findings"]
    s = f["summary"]
    window = " ".join(f"{k} {v}" for k, v in (("since", since_label), ("until", until_label)) if v) or "the whole ledger"
    when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(generated if generated is not None else time.time()))
    head = (f"<title>Prefixwise report</title><style>{_CSS}</style>"
            # The numbers, as `report --json` prints them. Every <, > and & is a JSON escape, so no value from
            # the ledger (a model id like `x<!--<script>`) can end the element or put the browser's parser in
            # a state where </script> no longer closes it; the JSON value is the same.
            '<script type="application/json" id="prefixwise-report">' + _script_json(data) + "</script>")
    body = [f'<main><h1>Prefixwise report</h1><p class="muted">{_e(window)}, generated {_e(when)} by '
            f"Prefixwise {_e(__version__)}. Hashes, counts and verdicts only: no prompt text.</p>"]
    if before:
        from .next_step import compare
        body += [_compare(compare(before[1], f, before[0], window)), _first(f["first"], [], "What to change next")]
    if not (s.get("requests") or s.get("requests_failed")):
        body.append("<section><h2>No requests yet</h2><p>"
                    + ("Nothing was recorded in this window. Widen or drop <code>--since</code> and <code>--until</code>."
                       if since is not None else
                       "Run an agent through Prefixwise first (<code>prefixwise run -- &lt;your agent&gt;</code>, "
                       "or <code>prefixwise serve</code>), or try <code>prefixwise demo</code>.")
                    + "</p></section>")
    else:
        if not before:
            from .next_step import rerun_steps
            body.append(_first(f["first"], rerun_steps(f["first"], command, since, until)))
        body += [_summary(f, data.get("ttft")), _bill(f), _causes(f), _session_section(_sessions(led, since, until=until))]
        body.append("<section><details><summary>The same report as text (<code>prefixwise report</code>)</summary>"
                    f"<pre>{_e(render_text(f))}</pre></details></section>")
    body.append("</main>")
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            '<meta name="viewport" content="width=device-width, initial-scale=1">' + head + "</head><body>"
            + "".join(body) + "</body></html>\n")
