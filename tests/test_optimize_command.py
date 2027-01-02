"""The optional command is not the proxy's --optimize flag."""

import json
from importlib import metadata

import pytest

from prefixwise.cli import main


def register(site, name="sample_optimizer", target="sample_optimizer:run"):
    dist = site / f"{name}-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
    (dist / "entry_points.txt").write_text(f"[prefixwise.commands.v1]\noptimize = {target}\n")
    # A directory's listing is cached until its mtime changes, which can take a few milliseconds: without this, a
    # second provider registered right after a discovery can go unseen.
    metadata.MetadataPathFinder().invalidate_caches()


@pytest.fixture
def site(tmp_path, monkeypatch):
    # Only discover packages in the fixture, even if a real provider is installed.
    distributions = metadata.distributions
    monkeypatch.setattr(metadata, "distributions", lambda: distributions(path=[str(tmp_path)]))
    monkeypatch.setenv("PREFIXWISE_OPTIMIZE_PROVIDER", "Sample.Optimizer")
    monkeypatch.syspath_prepend(str(tmp_path))
    return tmp_path


def test_provider_owns_flags_help_and_exit_status(site, capsys):
    register(site)
    (site / "sample_optimizer.py").write_text("import json\ndef run(argv):\n    print(json.dumps(argv))\n    return 7\n")
    args = ["--app", "checkout", "--json", "--", "two words"]
    for argv in [["optimize", *args], ["optimize", "--help"], ["help", "optimize"]]:
        assert main(argv) == 7
        assert json.loads(capsys.readouterr().out) == (args if "--app" in argv else ["--help"])


def test_no_provider(site, capsys):
    assert main(["optimize", "--app", "checkout"]) == 2
    assert "install a provider" in capsys.readouterr().err


def test_reject_before_import(site, monkeypatch, capsys):
    register(site, target="never_import:run")
    (site / "never_import.py").write_text("raise AssertionError('unexpected import')")
    monkeypatch.delenv("PREFIXWISE_OPTIMIZE_PROVIDER")
    assert main(["help", "optimize"]) == 2
    assert "set PREFIXWISE_OPTIMIZE_PROVIDER" in capsys.readouterr().err
    monkeypatch.setenv("PREFIXWISE_OPTIMIZE_PROVIDER", "never_import:run")
    assert main(["optimize"]) == 2
    assert "does not match" in capsys.readouterr().err
    monkeypatch.setenv("PREFIXWISE_OPTIMIZE_PROVIDER", "sample-optimizer")
    register(site, name="second")
    assert main(["optimize"]) == 2
    assert "multiple optimizers" in capsys.readouterr().err


@pytest.mark.parametrize("target, reason", [("no_such_optimizer:run", "cannot load"), ("sys:version", "callable"),
                                            ("builtins:list", "integer exit status"), ("sys:getrecursionlimit", "optimizer failed")])
def test_invalid_provider(site, target, reason, capsys):
    register(site, target=target)
    assert main(["optimize"]) == 2
    assert reason in capsys.readouterr().err


def test_no_discovery_for_existing_commands(monkeypatch):
    monkeypatch.setenv("PREFIXWISE_OPTIMIZE_PROVIDER", "sample-optimizer")
    monkeypatch.setattr(metadata, "entry_points", lambda **kw: pytest.fail("unexpected discovery"))
    for argv in [["--help"], ["help", "demo"], ["run", "--optimize", "--help"], ["serve", "--help"]]:
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 0
