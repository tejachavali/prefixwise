"""Named exports are data, never apps to import or execute. All inputs here are synthetic."""

import json
import os

import pytest

from prefixwise import registry, trace_file
from prefixwise.cli import main
from test_inspect import MARK, chat, otlp, row, waste, write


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
            assert report == {"app": "sample", **expected}
            assert "2 requests, 1,200 tokens" in short and "To test:" in short and "not what a fix" in short
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert list(tmp_path.rglob("*")) == [path.parent, path]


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
