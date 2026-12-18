"""`prefixwise report --html` (#274): one self-contained page, the same numbers as `report --json`,
and no prompt text."""

import json
import re
from html.parser import HTMLParser

import pytest

from prefixwise.cli import main
from prefixwise.html_report import render
from prefixwise.ledger import Ledger
from prefixwise.proxy import PrefixwiseProxy

MARKER = "ZEBRA-PLUM-7741-never-in-the-page"


class _Page(HTMLParser):
    """Every tag, its attributes, and the embedded report JSON."""

    def __init__(self):
        super().__init__()
        self.tags, self.data, self._in_json = [], None, False

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))
        self._in_json = tag == "script" and dict(attrs).get("id") == "prefixwise-report"

    def handle_endtag(self, tag):
        self._in_json = False

    def handle_data(self, data):
        if self._in_json:
            self.data = json.loads(data)


def _parse(page: str) -> _Page:
    p = _Page()
    p.feed(page)
    return p


@pytest.fixture(scope="module")
def demo_ledger(tmp_path_factory):
    """The demo's "before" ledger: tool_reserialize, volatile_system, history_edit and hits."""
    out = tmp_path_factory.mktemp("demo")
    assert main(["demo", "--keep", str(out), "--no-color", "--pause", "0"]) == 0
    return str(out / "before.db")


def _turns(path, system: str, session="s", n=3, model="claude-sonnet-4-5"):
    """n turns of one conversation through the mock proxy, the system prompt carrying `system`."""
    p = PrefixwiseProxy(ledger_path=path, mock=True, fixes=(), engine="", kv_events="", otel="", collector_url="")
    msgs = []
    for i in range(n):
        msgs = [*msgs, {"role": "user", "content": f"{MARKER} question {i}"}]
        body = {"model": model, "max_tokens": 9, "messages": msgs,
                "system": f"{system} You are careful. " * 200 + f" Today 2026-12-0{i + 1}"}
        p.handle("anthropic", body, {"x-prefixwise-session-id": session})
        msgs = [*msgs, {"role": "assistant", "content": f"{MARKER} answer {i}"}]
    p.close()


def test_one_file_that_fetches_nothing(demo_ledger):
    page = render(Ledger(demo_ledger))
    parsed = _parse(page)
    tags = {t for t, _ in parsed.tags}
    assert not tags & {"img", "link", "iframe", "object", "embed", "video", "audio"}
    assert all("src" not in a for t, a in parsed.tags if t == "script")
    assert not re.search(r"""(?:src|href)\s*=\s*["']?\s*(?:https?:)?//""", page, re.I)
    assert "@import" not in page and "url(" not in page


def test_the_numbers_are_report_json(demo_ledger, capsys):
    main(["report", "--ledger", demo_ledger, "--json"])
    printed = json.loads(capsys.readouterr().out)
    page = render(Ledger(demo_ledger))
    assert _parse(page).data == printed
    s = printed["findings"]["summary"]
    for shown in (f"{s['requests']:,}", f"{s['prompt_tokens']:,}", f"{s['avoidable_tokens']:,}"):
        assert shown in page
    for cause in printed["findings"]["waste"]:  # every avoidable cause, with its fix
        assert f"<code>{cause['cause']}</code>" in page
        assert cause["fix"].split(" (")[0] in page
    from prefixwise.findings import ceiling_line
    figures = re.search(r"from ([\d.]+%) to (up to )?([\d.]+%)", ceiling_line(s))  # the text's, rounded down
    assert f"{figures.group(2) or ''}{figures.group(3)} with the fixes below" in page


def test_the_costliest_session_turn_by_turn(demo_ledger):
    led = Ledger(demo_ledger)
    page = render(led)
    sid = led.latest_session()
    assert sid in page
    for t in led.turns(sid):
        if t.get("first_changed"):
            assert f"<code>{t['first_changed']}</code>" in page


def test_no_prompt_text(tmp_path):
    path = str(tmp_path / "l.db")
    _turns(path, MARKER)
    page = render(Ledger(path))
    assert Ledger(path).summary()["requests"] == 3
    assert MARKER not in page and "ZEBRA" not in page


def test_ids_from_the_ledger_are_escaped(tmp_path):
    path = str(tmp_path / "l.db")
    _turns(path, "Rules.", session='<script>alert(1)</script>"x', n=2)
    page = render(Ledger(path))
    assert "<script>alert(1)" not in page and "&lt;script&gt;alert(1)&lt;/script&gt;&quot;x" in page
    assert _parse(page).data is not None  # the embedded JSON still parses: "</" cannot end its element
    assert page.count("</script>") == 1


def test_an_empty_ledger_and_an_empty_window(tmp_path):
    path = str(tmp_path / "empty.db")
    Ledger(path)  # created, with no rows
    page = render(Ledger(path))
    assert "No requests yet" in page and "prefixwise demo" in page
    _turns(path, "Rules.", n=2)
    page = render(Ledger(path), since=4e9, since_label="2096")
    assert "No requests yet" in page and "--since" in page


def test_the_cli_writes_the_file(demo_ledger, tmp_path, capsys):
    out = tmp_path / "r.html"
    assert main(["report", "--ledger", demo_ledger, "--html", str(out)]) == 0
    assert "Wrote" in capsys.readouterr().out and out.read_text().startswith("<!doctype html>")
    assert main(["report", "--ledger", demo_ledger, "--html", "-"]) == 0
    assert capsys.readouterr().out.startswith("<!doctype html>")
    assert main(["report", "--ledger", demo_ledger, "--html", str(tmp_path / "missing" / "r.html")]) == 1
    assert "cannot write" in capsys.readouterr().err  # a sentence, not a traceback
    for clash in (["--json"], ["--share"], ["--by", "model"], ["--session", "latest"], ["--detail"]):
        assert main(["report", "--ledger", demo_ledger, "--html", str(out), *clash]) == 2
        assert "cannot be combined" in capsys.readouterr().err


def test_without_a_file_the_name_has_the_time_and_never_overwrites(demo_ledger, tmp_path, monkeypatch, capsys):
    import time

    from prefixwise.cli import _report_html_names

    monkeypatch.chdir(tmp_path)
    when = time.mktime((2026, 12, 7, 16, 5, 9, 0, 0, -1))
    assert next(_report_html_names(when)) == "prefixwise-report-2026-12-07-16-05-09.html"
    monkeypatch.setattr(time, "time", lambda: when)  # the same second, three times
    for _ in range(3):
        assert main(["report", "--ledger", demo_ledger, "--html"]) == 0
    names = sorted(p.name for p in tmp_path.glob("prefixwise-report-*.html"))
    assert names == ["prefixwise-report-2026-12-07-16-05-09-2.html", "prefixwise-report-2026-12-07-16-05-09-3.html",
                     "prefixwise-report-2026-12-07-16-05-09.html"]
    assert "prefixwise-report-2026-12-07-16-05-09-3.html" in capsys.readouterr().out
    assert main(["report", "--ledger", demo_ledger, "--html", "--json"]) == 2  # still refused with --json


def test_a_hostile_model_id_cannot_break_the_embedded_json(tmp_path):
    """From the review of #279: a model id like `x<!--<script>` went raw into the embedded JSON (it is an
    unpriced model), and the browser then never closed the <script>, so the page body disappeared."""
    path = str(tmp_path / "l.db")
    hostile = "x<!--<script>"
    _turns(path, "Rules.", n=2, model=hostile)
    page = render(Ledger(path))
    parsed = _parse(page)
    assert hostile in json.dumps(parsed.data)  # the same value, read back
    assert hostile in [m if isinstance(m, str) else m.get("model") for m in parsed.data["findings"]["unpriced_models"]]
    script = page[page.index('id="prefixwise-report">'):page.index("</script>")]
    assert not set("<>&") & set(script.split(">", 1)[1])  # no <, > or & inside the element at all
    assert page.count("<script") == 1 and page.count("</script>") == 1
    assert "main" in {t for t, _ in parsed.tags} and "h2" in {t for t, _ in parsed.tags}  # the body is there


def test_the_file_is_owner_only(demo_ledger, tmp_path):
    import os
    import stat

    out = tmp_path / "r.html"
    assert main(["report", "--ledger", demo_ledger, "--html", str(out)]) == 0
    assert stat.S_IMODE(os.stat(out).st_mode) == 0o600


def test_limit_gives_the_json_of_report_json_with_the_same_limit(demo_ledger, tmp_path, capsys):
    main(["report", "--ledger", demo_ledger, "--json", "--limit", "1"])
    printed = json.loads(capsys.readouterr().out)
    out = tmp_path / "r.html"
    assert main(["report", "--ledger", demo_ledger, "--html", str(out), "--limit", "1"]) == 0
    assert _parse(out.read_text()).data == printed and len(printed["rows"]) == 1


def _openai_turns(path, n=4):
    """One conversation on OpenAI's API (no cache writes reported) whose system prompt changes in a date each
    turn: volatile_system waste whose avoidable tokens are an upper bound."""
    p = PrefixwiseProxy(ledger_path=path, mock=True, fixes=(), engine="", kv_events="", otel="", collector_url="")
    msgs = []
    for i in range(n):
        msgs = [*msgs, {"role": "user", "content": f"question {i}"}]
        p.handle("openai", {"model": "gpt-5", "messages": [
            {"role": "system", "content": "You are careful. " * 300 + f" Today 2026-12-0{i + 1}"}, *msgs]},
            {"x-prefixwise-session-id": "s"})
        msgs = [*msgs, {"role": "assistant", "content": f"answer {i}"}]
    p.close()


def test_the_page_says_what_the_text_says_on_a_provider_without_cache_writes(tmp_path):
    """From the review of #279: the if-fixed share is the text's (rounded down, never 100% when it is not),
    and avoidable tokens that are an upper bound say so ("at most", "up to") on the page as in the text."""
    from prefixwise.findings import findings, render as render_text

    path = str(tmp_path / "l.db")
    _openai_turns(path)
    led = Ledger(path)
    f = findings(led)
    s = f["summary"]
    assert (s.get("avoidable_upper_bound") or {}).get("requests") and s["avoidable_tokens"]
    text, page = render_text(f), render(led)
    ceiling = re.search(r"from ([\d.]+%) to (up to )?([\d.]+%)", text)
    assert ceiling, text
    assert f"{ceiling.group(2) or ''}{ceiling.group(3)} with the fixes below" in page
    assert f'<div class="value">{ceiling.group(1)}</div>' in page
    at_most = re.search(r"Avoidable: (at most )?([\d,]+) tokens", text)
    assert f'<div class="value">{at_most.group(1) or ""}{at_most.group(2)}</div>' in page
    assert "is an upper bound" in page and "is an upper bound" in text


def test_no_waste_says_what_the_text_says(tmp_path):
    from prefixwise.findings import findings, render as render_text

    path = str(tmp_path / "l.db")
    p = PrefixwiseProxy(ledger_path=path, mock=True, fixes=(), engine="", kv_events="", otel="", collector_url="")
    msgs = []
    for i in range(3):
        msgs = [*msgs, {"role": "user", "content": f"q {i}"}]
        p.handle("openai", {"model": "gpt-5", "messages": [{"role": "system", "content": "You are careful. " * 300},
                                                          *msgs]}, {"x-prefixwise-session-id": "s"})
        msgs = [*msgs, {"role": "assistant", "content": f"a {i}"}]
    p.close()
    led = Ledger(path)
    text = render_text(findings(led))
    line = next(x for x in text.splitlines() if x.startswith("No avoidable waste found"))
    assert line.replace("'", "&#x27;") in render(led)


def test_no_waste_with_only_shed_turns_unjudged_says_what_the_text_says(tmp_path):
    """From the review of #279: turns an edge shed under load are not judged, like those with no cached tokens
    reported, so with only those among the unknown rows the page says "in the prompts", as `prefixwise report`
    does, not "among the misses whose cause is known" (findings.no_waste_line, which both call)."""
    from test_shed import _wire

    from prefixwise.collector import Collector
    from prefixwise.findings import findings, render as render_text
    from prefixwise.pricing import PriceTable

    path = str(tmp_path / "l.db")
    p = PrefixwiseProxy(ledger_path=path, mock=True, fixes=(), engine="", kv_events="", otel="", collector_url="")
    msgs = []
    for i in range(3):
        msgs = [*msgs, {"role": "user", "content": f"q {i}"}]
        p.handle("openai", {"model": "gpt-5", "messages": [{"role": "system", "content": "You are careful. " * 300},
                                                          *msgs]}, {"x-prefixwise-session-id": "s"})
        msgs = [*msgs, {"role": "assistant", "content": f"a {i}"}]
    p.close()
    led = Ledger(path)
    Collector(led, PriceTable.load()).ingest_many([_wire(rid="shed-1", shed=0.5)])
    led.flush()
    f = findings(led)
    assert f["shed_under_load"] == 1 and not f.get("cache_not_reported")
    text = render_text(f)
    line = next(x for x in text.splitlines() if x.startswith("No avoidable waste found"))
    assert line.startswith("No avoidable waste found in the prompts."), line
    # The page's own section, not the text report it also carries.
    from prefixwise.html_report import _causes
    assert line.replace("'", "&#x27;") in _causes(f)
    assert "whose cause is known" not in _causes(f)


def test_a_detail_with_advice_gives_it_on_the_page_as_in_the_text(tmp_path):
    """From the review of #279: under an avoidable cause, a detail that has its own advice (findings.DETAIL_FIX)
    gives it on the page, in the text report's words ("For those: ...")."""
    from prefixwise.findings import DETAIL_FIX, findings, render as render_text
    from prefixwise.html_report import _causes

    path = str(tmp_path / "l.db")
    _openai_turns(path)
    f = findings(Ledger(path))
    assert f["waste"]
    detail = "volatile_prefix_at_start"
    f["waste"][0]["details"] = [{"detail": detail, "requests": 2, "what": "another session had the same prefix"}]
    advice = f"For those: {DETAIL_FIX[detail]}"
    assert f"     {advice}" in render_text(f).splitlines()
    assert advice.replace("'", "&#x27;") in _causes(f)
    # A detail with no advice of its own adds no line.
    f["waste"][0]["details"] = [{"detail": "not_a_detail", "requests": 2, "what": "x"}]
    assert "For those:" not in _causes(f)


def test_an_expected_cause_gives_its_details_and_their_fixes_on_the_page_as_in_the_text(tmp_path):
    """From the review of #279: the text report prints each detail under an expected cause, with its fix
    (findings.DETAIL_FIX); the page's Expected table gave neither. That is where volatile_prefix_at_start,
    wait_outlasted_cache and session_header_dropped show up."""
    from prefixwise.findings import DETAIL_FIX, findings, render as render_text
    from prefixwise.html_report import _causes, _e

    path = str(tmp_path / "l.db")
    _openai_turns(path)
    f = findings(Ledger(path))
    first = next(e for e in f["expected"] if e["cause"] == "first_write")
    detail = "volatile_prefix_at_start"
    first["details"] = [{"detail": detail, "requests": 1, "what": "the <system> prompt starts with a date & time"}]
    text = render_text(f).splitlines()
    line = f"1 x {first['what'].split(':')[0]}: the <system> prompt starts with a date & time."
    assert f"  {line}" in text and f"     Fix: {DETAIL_FIX[detail]}" in text
    # The page's own Expected section, not the text report it also carries; escaped like every other string.
    page = _causes(f)
    expected = page[page.index("<h3>Expected</h3>"):]
    assert _e(line) in expected and "<system>" not in page
    assert f"<b>Fix</b>: {_e(DETAIL_FIX[detail])}" in expected
    # A detail with no advice of its own gives its line and no fix.
    first["details"] = [{"detail": "not_a_detail", "requests": 1, "what": "x"}]
    expected = _causes(f)[_causes(f).index("<h3>Expected</h3>"):]
    assert "1 x " in expected and "<b>Fix</b>" not in expected
