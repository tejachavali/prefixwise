"""Named exports are data, never apps to import or execute. All inputs here are synthetic."""

import json
import os

import pytest

from prefixwise import execution, registry, trace_file
from prefixwise.cli import main
from test_inspect import MARK, chat, otlp, row, span, waste, write


def register(root, *docs, app="sample"):
    folder = root / app
    folder.mkdir()
    write(folder, *docs)
    return folder / "trace.jsonl"


def test_named_views_match_inspect_and_do_not_write(tmp_path, capsys, monkeypatch):
    path = register(tmp_path, waste(0, "history_edit", 500), waste(1, "history_edit", 700), row(2))
    before = path.read_bytes(), path.stat().st_mtime_ns
    monkeypatch.setenv("PREFIXWISE_REGISTRY", str(tmp_path))
    expected = trace_file.inspect_file(str(path))
    for view in ("describe", "doctor", "observe", "diagnose"):
        args = [view, "--app", "sample"]
        assert main([*args, "--json"]) == 0
        text = capsys.readouterr().out
        report = json.loads(text)
        assert MARK not in text and report == registry.app_report(tmp_path, "sample", view)
        assert report["source"] == "ledger" and report["graph"] == expected["graph"]
        assert main([*args, "--verbose"]) == 0
        verbose = capsys.readouterr().out
        assert MARK not in verbose and "gateway / proxy" in verbose
        assert main(args) == 0
        short = capsys.readouterr().out
        assert MARK not in short
        if view == "describe":
            assert "gateway / proxy" in short and "review" not in report
        if view == "doctor":
            assert report["status"] == "review" and report["measured"] == 3
        if view == "observe":
            assert report["usage"] == dict(measured=3, prompt_tokens=18000, cached_tokens=5500, uncached_tokens=12500)
            assert "fix" not in text and "To test:" not in verbose
        if view == "diagnose":
            assert report == {"app": "sample", **expected, **execution.analyze(trace_file.load(str(path)))}
            assert "2 requests, 1,200 tokens" in short and "To test:" in short and "not what a fix" in short
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert list(tmp_path.rglob("*")) == [path.parent, path]


@pytest.mark.parametrize("doc", [waste(0, "history_edit", 500), otlp(chat(1))])
def test_diagnose_file_matches_named_export_without_a_registry(tmp_path, monkeypatch, capsys, doc):
    path = register(tmp_path, doc)
    expected = dict(registry.app_report(tmp_path, "sample", "diagnose"), app="file")
    path = path.rename(tmp_path / f"my {MARK}.json")
    (tmp_path / "sample").rmdir()
    before = path.read_bytes(), path.stat().st_mtime_ns
    assert main(["diagnose", str(path), "--json"]) == 0
    raw = capsys.readouterr().out
    assert MARK not in raw and json.loads(raw) == expected
    monkeypatch.setenv("PREFIXWISE_REGISTRY", str(tmp_path / "missing"))
    assert main(["diagnose", "--file", str(path), "--verbose"]) == 0
    assert capsys.readouterr().out == registry.render("diagnose", expected, True) + "\n"
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert list(tmp_path.iterdir()) == [path]


def test_diagnose_requires_one_source(capsys):
    for args in ([], ["--file", MARK, "--app", "sample"], [MARK, "--app", "sample"], [MARK, "--file", MARK]):
        with pytest.raises(SystemExit) as exc:
            main(["diagnose", *args])
        assert exc.value.code == 2 and MARK not in capsys.readouterr().err
    assert main(["diagnose", "--file", MARK, "--registry", MARK]) == 2
    err = capsys.readouterr().err
    assert "--registry" in err and MARK not in err


@pytest.mark.parametrize("options", [[], ["--file"]])
def test_diagnose_missing_file(tmp_path, capsys, options):
    assert main(["diagnose", *options, str(tmp_path / MARK), "--json"]) == 2
    out, err = capsys.readouterr()
    assert not out and "file not found" in err and MARK not in err and str(tmp_path) not in err


@pytest.mark.parametrize("raw", [b"", b"\xff", MARK.encode(), b"{}"])
def test_diagnose_format_errors_are_not_inspect_errors(tmp_path, capsys, raw):
    path = register(tmp_path, row())
    path.write_bytes(raw)
    for args in ([str(path)], ["--app", "sample", "--registry", str(tmp_path)]):
        assert main(["diagnose", *args, "--json"]) == 2
        out, err = capsys.readouterr()
        assert not out and "inspect" not in err and MARK not in err and str(tmp_path) not in err
        assert "JSON Lines" in err and "OTLP JSON" in err
    assert main(["inspect", str(path)]) == 2
    assert "inspect reads" in capsys.readouterr().err


def test_diagnose_scope_error(tmp_path, capsys):
    path = write(tmp_path, row(org=MARK), row(1, org="other"))
    assert main(["diagnose", "--file", path]) == 2
    out, err = capsys.readouterr()
    assert not out and "organization labels differ" in err and "inspect" not in err and MARK not in err


def test_diagnose_file_refuses_unsafe_inputs_without_echoing_them(tmp_path, capsys):
    target = register(tmp_path, row())
    path = tmp_path / MARK

    def refused():
        assert main(["diagnose", "--file", str(path), "--json"]) == 2
        out, err = capsys.readouterr()
        assert not out and err and MARK not in err and str(tmp_path) not in err
        assert "file not found" not in err

    for create in (lambda: path.symlink_to(target), lambda: os.link(target, path), lambda: os.mkfifo(path)):
        create()
        refused()
        path.unlink()
    path.write_text(json.dumps(row()) + '\n{"' + MARK + '": NaN}')
    refused()
    with path.open("wb") as f:
        f.truncate(trace_file.MAX_BYTES + 1)
    refused()
    path.unlink()
    path.mkdir()
    refused()


def timed(operation, n, parent, start, end, **attrs):
    return dict(span(n, parent, gen_ai__operation__name=operation, **attrs),
                startTimeUnixNano=str(start), endTimeUnixNano=str(end))


def test_execution_diagnosis_survives_cache_abstention(tmp_path, monkeypatch, capsys):
    origin = 1_700_000_000_000_000_000
    groups = []
    for n in (1, 4, 7):
        start = origin + n * 10_000_000
        groups.append(otlp(timed("invoke_agent", n, None, start, start + 9_000_000, trace=n),
                           timed("embeddings", n + 2, n, start + 4_000_000, start + 8_000_000,
                                 trace=n, prefixwise__reply_ns=8_000_000),
                           timed("embeddings", n + 1, n, start, start + 2_000_000,
                                 trace=n, prefixwise__reply_ns=2_000_000)))
    register(tmp_path, *groups)
    monkeypatch.setenv("PREFIXWISE_REGISTRY", str(tmp_path))
    observed = registry.app_report(tmp_path, "sample")
    assert "findings" not in observed and observed["usage"]["prompt_tokens"] is None
    for view in ("observe", "diagnose"):
        args = [view, "--app", "sample"]
        assert main([*args, "--json"]) == 0
        text = capsys.readouterr().out
        report = json.loads(text)
        assert report == registry.app_report(tmp_path, "sample", view)
        assert report["workload"]["model_calls"] == 6 and report["execution"]["serial_groups"] == 3
        assert report["latency"]["operations"]["embeddings"]["p95"] == 4_000_000
        for key in ("workload", "execution", "latency"):
            assert report[key] == observed[key]
        assert main(args) == 0
        short = capsys.readouterr().out
        assert "80.00% of accumulated reply wait (6 replies in 3 groups). Not a speedup estimate." in short
        assert "embeddings: 6; p50 2 ms, p95 4 ms" in short and "3 parents with 2 each" in short
        assert main([*args, "--verbose"]) == 0
        verbose = capsys.readouterr().out
        assert "request-ns" in verbose and "p99 4 ms" in verbose
        for result in (text, short, verbose):
            assert MARK not in result and str(origin) not in result
            assert ("batching" in result) == (view == "diagnose")
        if view == "diagnose":
            assert short.index("batching") < short.index("Cache review: ABSTAIN")
            assert report["review"]["requests"]["read"] == 0


def test_insufficient_timing_is_not_serial_or_zero_latency(tmp_path, capsys):
    register(tmp_path, otlp(timed("invoke_agent", 1, None, 10, 100),
                            timed("execute_tool", 2, 1, 60, 20), span(3, 1, gen_ai__operation__name="execute_tool")))
    assert main(["diagnose", "--app", "sample", "--registry", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "execute_tool: 2; latency unknown" in out and "1 missing, 1 invalid" in out
    assert "Sibling overlap unknown" in out and "Next:" not in out and "reply wait" not in out


def test_counts_only_inner_calls_and_measured_zero(tmp_path):
    register(tmp_path, otlp(chat(1, prompt=900, cached=100), chat(2, 1, prompt=100, cached=0),
                            chat(3, 1, prompt=400)))
    report = registry.app_report(tmp_path, "sample")
    assert report["requests"]["read"] == 2 and report["requests"]["no_usage"] == 1
    assert report["usage"] == dict(measured=1, prompt_tokens=100, cached_tokens=0, uncached_tokens=100)
    review = registry.app_report(tmp_path, "sample", "diagnose")["review"]
    assert review["status"] == "observe" and review["findings"][0]["cause"] is None
    assert review["findings"][0]["fix"] is None


@pytest.mark.parametrize("docs", [(otlp(chat(1, prompt=500)),), (row(1), row(1)), (row(cached_tokens=6001),)])
def test_no_measured_usage_is_not_zero(tmp_path, docs, capsys):
    register(tmp_path, *docs)
    assert registry.app_report(tmp_path, "sample")["usage"] == dict(
        measured=0, prompt_tokens=None, cached_tokens=None, uncached_tokens=None)
    for view in ("doctor", "diagnose"):
        assert main([view, "--app", "sample", "--registry", str(tmp_path)]) == 0
        out = capsys.readouterr().out
        assert "ABSTAIN" in out and "To test:" not in out


def test_discover_shape_only_explicit_root_wins(tmp_path, monkeypatch, capsys):
    register(tmp_path, MARK, app="z9")  # discovery does not read it
    register(tmp_path, row(), app="a-b")
    register(tmp_path, row(), app="bad_name")
    monkeypatch.setenv("PREFIXWISE_REGISTRY", str(tmp_path / "absent"))
    assert main(["discover", "--registry", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"apps": ["a-b", "z9"]}
    monkeypatch.delenv("PREFIXWISE_REGISTRY")
    monkeypatch.chdir(tmp_path)
    assert main(["discover"]) == 2
    assert "--registry" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        main(["discover", "--verbose", "--json"])
    assert exc.value.code == 2


@pytest.mark.parametrize("app", ["../sample", "sample/foo", "Sample", "a" * 64, "", "absent"])
def test_exact_slug(tmp_path, app):
    register(tmp_path, row())
    with pytest.raises(trace_file.TraceFileError):
        registry.app_report(tmp_path, app)


def test_links_special_files_extra_files_and_size(tmp_path):
    path = register(tmp_path, row())
    (tmp_path / "alias").symlink_to(path.parent, target_is_directory=True)
    with pytest.raises(trace_file.TraceFileError):
        registry.app_report(tmp_path, "alias")
    other = path.parent / "other"
    other.touch()
    assert registry.discover(tmp_path) == []
    with pytest.raises(trace_file.TraceFileError):
        registry.app_report(tmp_path, "sample")
    other.unlink()
    target = path.rename(tmp_path / "saved")
    for create in (lambda: path.symlink_to(target), lambda: os.link(target, path), lambda: os.mkfifo(path)):
        create()
        assert registry.discover(tmp_path) == []
        with pytest.raises(trace_file.TraceFileError):
            registry.app_report(tmp_path, "sample")
        path.unlink()
    with path.open("wb") as f:
        f.truncate(trace_file.MAX_BYTES + 1)
    with pytest.raises(trace_file.TraceFileError, match="larger"):
        registry.app_report(tmp_path, "sample")


@pytest.mark.parametrize("bad", [MARK, '{"a":1,"a":2}', {**row(1), **otlp(chat(2))}])
def test_never_reports_a_partial_file(tmp_path, capsys, bad):
    register(tmp_path, row(), bad)
    assert main(["diagnose", "--app", "sample", "--registry", str(tmp_path), "--json"]) == 2
    out, err = capsys.readouterr()
    assert not out and err and MARK not in err and str(tmp_path) not in err


def test_root_link_and_registry_limit(tmp_path, monkeypatch):
    register(tmp_path, row())
    alias = tmp_path / "link"
    alias.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(trace_file.TraceFileError):
        registry.discover(str(alias) + "/")
    monkeypatch.setattr(registry, "_MAX_ENTRIES", 1)
    with pytest.raises(trace_file.TraceFileError, match="more than"):
        registry.discover(tmp_path)


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    from prefixwise.ledger import Ledger, LedgerEntry

    root = tmp_path / "exports"
    root.mkdir()
    path = tmp_path / f"{MARK}.db"
    led = Ledger(str(path))
    for i in range(2):
        led.record(LedgerEntry(session_id=MARK, agent_id="a", provider="openai", model="m", org="shop",
                               request_id=f"r{i}", cause="history_edit", legit=False, prompt_tokens=1000,
                               cached_tokens=100, avoidable_tokens=500, avoidable_cost=None))
    led.close()
    monkeypatch.setenv("PREFIXWISE_REGISTRY", str(root))
    return root, path, ["export", "--ledger", str(path), "--register", "checkout"]


def test_register_is_private_filtered_jsonl_and_never_overwrites(snapshot, capsys):
    root, path, args = snapshot
    before = path.read_bytes()
    filters = ["--since", "0", "--where", "org=shop", "--format", "jsonl"]
    assert main([*args, *filters]) == 0
    out, err = capsys.readouterr()
    assert not out and "checkout" in err and MARK not in err and path.read_bytes() == before
    assert registry.discover(root) == ["checkout"]
    target = root / "checkout" / "trace.jsonl"
    assert target.parent.stat().st_mode & 0o777 == 0o700 and target.stat().st_mode & 0o777 == 0o600
    saved = target.read_bytes(), target.stat().st_ino
    assert main([*args[:3], *filters]) == 0
    assert saved[0] == capsys.readouterr().out.encode()
    assert registry.app_report(root, "checkout")["usage"]["prompt_tokens"] == 2000
    assert registry.app_report(root, "checkout", "diagnose")["review"]["status"] == "review"
    assert main(args) == 2
    assert saved == (target.read_bytes(), target.stat().st_ino)


def test_register_requires_explicit_choices(snapshot, monkeypatch, capsys):
    root, path, args = snapshot
    monkeypatch.setenv("PREFIXWISE_LEDGER_PATH", str(path))
    for flags in (["--baseline"], ["--format", "csv"], ["-o", str(path)], ["--where", MARK], ["--since", MARK]):
        assert main([*args, *flags]) == 2
    assert main(["export", "--register", "checkout"]) == 2
    assert main([*args[:3], "--registry", str(root)]) == 2
    for slug in ("", "../escape", "Bad", "x" * 64):
        assert main([*args[:-1], slug]) == 2
    monkeypatch.delenv("PREFIXWISE_REGISTRY")
    assert main(args) == 2
    assert main([*args, "--registry", str(root / "missing")]) == 2
    assert not list(root.iterdir()) and MARK not in capsys.readouterr().err
    assert main([*args, "--registry", str(root)]) == 0


@pytest.mark.parametrize("change", ["UPDATE entries SET org='other' WHERE id=1", "DELETE FROM entries",
                                    "UPDATE entries SET status=999", "ALTER TABLE entries ADD COLUMN prompt TEXT",
                                    "UPDATE entries SET model=x'ff'"])
def test_register_refuses_bad_or_mixed_exports(snapshot, change, capsys):
    import sqlite3

    root, path, args = snapshot
    conn = sqlite3.connect(path)
    conn.execute(change)
    conn.commit()
    conn.close()
    assert main(args) == 2
    out, err = capsys.readouterr()
    assert not out and err and MARK not in err and not list(root.iterdir())
    if "org=" in change:
        assert main([*args, "--where", "org=shop"]) == 0
        assert registry.app_report(root, "checkout")["usage"]["prompt_tokens"] == 1000


@pytest.mark.parametrize("module,limit", [(trace_file, "MAX_BYTES"), (trace_file, "MAX_RECORDS"),
                                          (registry, "_MAX_ENTRIES")])
def test_registration_limits(snapshot, monkeypatch, module, limit):
    root, path, args = snapshot
    (root / "other").touch()
    monkeypatch.setattr(module, limit, 1)
    assert main(args) == 2
    assert list(root.iterdir()) == [root / "other"]


def test_register_no_links_or_partial_publication(snapshot, monkeypatch):
    root, path, args = snapshot
    alias = path.with_suffix(".alias")
    alias.symlink_to(root, target_is_directory=True)
    assert main([*args, "--registry", str(alias) + "/"]) == 2
    assert main([*args, "--registry", str(alias) + "/."]) == 2
    source = path.with_suffix(".link")
    source.symlink_to(path)
    assert main(["export", "--ledger", str(source), *args[3:]]) == 2
    hardlink = path.with_suffix(".hardlink")
    os.link(path, hardlink)
    assert main(args) == 2
    hardlink.unlink()
    (root / "other").symlink_to(root, target_is_directory=True)
    assert main([*args[:-1], "other"]) == 2
    assert (root / "other").is_symlink()

    def fail(*a, **kw):
        assert registry.discover(root) == []
        raise OSError(MARK)

    monkeypatch.setattr(os, "link", fail)
    assert main(args) == 2
    assert list(root.iterdir()) == [root / "other"]


def test_register_only_reads_selected_current_sessions(snapshot, capsys):
    import sqlite3

    root, path, args = snapshot
    conn = sqlite3.connect(path)
    legacy = json.dumps(dict(session_id="old", account_uuid=MARK, device_id=MARK))
    conn.execute("UPDATE entries SET session_id=? WHERE id=1", (legacy,))
    conn.commit()
    conn.close()
    assert main(args) == 2
    out, err = capsys.readouterr()
    assert not out and MARK not in err and "migration" in err and not list(root.iterdir())
    assert main([*args, "--where", f"session={MARK}"]) == 0
    assert registry.app_report(root, "checkout")["usage"]["prompt_tokens"] == 1000


def test_agent_example_leads_with_findings_and_keeps_review(tmp_path, capsys):
    from pathlib import Path
    import runpy

    runpy.run_path(str(Path(__file__).parents[1] / "examples/agent_trace.py"), run_name="__main__")
    path = register(tmp_path, json.loads(capsys.readouterr().out))
    args = ["--registry", str(tmp_path), "--app", "sample"]
    assert main(["diagnose", *args]) == 0
    text = capsys.readouterr().out
    assert "lookup" not in text and "6/6 tool calls failed" in text.splitlines()[1]
    assert text.index("180s") < text.index("consecutive") < text.index("96.8%") < text.index("Workload:")
    assert "no successful calls to time" in text
    assert "6m 39s" in text and "e+" not in text and "Cache review: ABSTAIN" in text
    assert main(["diagnose", *args, "--json"]) == 0
    raw = capsys.readouterr().out
    assert "lookup" not in raw and json.loads(raw)["review"] == trace_file.inspect_file(str(path))["review"]
    assert main(["diagnose", str(path)]) == 0
    assert capsys.readouterr().out == text.replace("sample:", "file:", 1)
    for extra in ([], ["--verbose"], ["--json"]):
        assert main(["diagnose", *args, "--show-tool-names", *extra]) == 0
        named = capsys.readouterr().out
        assert "lookup" in named
        assert main(["diagnose", "--file", str(path), "--show-tool-names", *extra]) == 0
        assert capsys.readouterr().out == named.replace("sample", "file", 1)
    for command in (["observe", *args], ["inspect", str(path)]):
        assert main([*command, "--json"]) == 0
        assert "lookup" not in capsys.readouterr().out
        with pytest.raises(SystemExit) as exc:
            main([*command, "--show-tool-names"])
        assert exc.value.code == 2
    with pytest.raises(trace_file.TraceFileError, match="diagnose"):
        registry.app_report(tmp_path, "sample", "observe", show_tool_names=True)


def test_latency_labels_cover_minutes_without_exponents_or_rounding_to_sixty():
    from prefixwise.durations import duration

    assert duration(1) == "1 ns"
    assert duration(1500) == "1.5 µs"
    assert duration(1_500_000) == "1.5 ms"
    assert duration(59_999_999_999, minutes=True) == "1m 0s"
    assert duration(210_250_000_000, minutes=True) == "3m 30.25s"


@pytest.mark.parametrize("with_chats", [True, False])
def test_healthy_serial_agent_records_timing_without_an_alert(tmp_path, capsys, with_chats):
    def call(op, n, start, end, **attrs):
        return dict(timed(op, n, 1 if n > 1 else None, (1 + start) * 10**9, (1 + end) * 10**9, **attrs),
                    status={"code": 1})

    spans = [call("invoke_agent", 1, 0, 399)]
    if with_chats:
        spans += [call("chat", 2, 0, 90, gen_ai__usage__output_tokens=300),
                  call("chat", 9, 270, 399, gen_ai__usage__output_tokens=310)]
    spans += [call("execute_tool", i + 3, 90 + i * 30, 120 + i * 30, gen_ai__tool__name=f"step_{i}")
              for i in range(6)]
    register(tmp_path, otlp(*spans))
    args = ["diagnose", "--registry", str(tmp_path), "--app", "sample"]
    assert main([*args, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    kind = "mixed" if with_chats else "execute_tool"
    assert report["execution"]["by_operation"][kind]["serial_groups"] == 1
    assert report["findings"] == []
    assert main([*args, "--verbose"]) == 0
    text = capsys.readouterr().out
    assert "1 without overlap" in text and "Peak simultaneous siblings: 1" in text and "Next:" not in text
