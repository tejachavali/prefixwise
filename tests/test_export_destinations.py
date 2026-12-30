"""Exercise explicit export destinations with synthetic ledgers only."""

import csv
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

import pytest

from prefixwise import cli
from prefixwise.ledger import Ledger
from test_outcomes import add


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "input.db"
    led = Ledger(str(path))
    add(led, "sample", 1)
    led.set_task_outcome("sample", True, source="test")
    led.close()
    return path


FORMATS = [[], ["--format", "csv"], ["--baseline"], ["--with-outcomes"]]


def check_content(data, flags):
    if "csv" in flags:
        assert next(csv.DictReader(io.StringIO(data)))["task_id"] == "sample"
    elif "--baseline" in flags:
        assert json.loads(data)["models"]
    else:
        row = json.loads(data)
        assert row["task_id"] == "sample"
        if "--with-outcomes" in flags:
            assert row["task_source"] == "test" and row["task_success"] == 1


@pytest.mark.parametrize("flags", FORMATS)
@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_linked_output_preserves_names_inode_and_privacy(db, flags, kind):
    target, link = db.parent / "out", db.parent / "link"
    target.write_text("old" * 2000)
    target.chmod(0o644)
    if kind == "symlink":
        link.symlink_to(target.name)
    else:
        os.link(target, link)
    identity = target.stat(), link.lstat()
    assert cli.main(["export", "--ledger", str(db), *flags, "-o", str(link)]) == 0
    assert os.path.samestat(identity[0], target.stat()) and os.path.samestat(identity[1], link.lstat())
    assert target.samefile(link) and stat.S_IMODE(target.stat().st_mode) == 0o600
    check_content(target.read_text(), flags)


@pytest.mark.parametrize("flags", FORMATS)
@pytest.mark.parametrize("pipe", [True, False])
def test_dev_stdout_uses_the_callers_stream_without_chmod(db, flags, pipe):
    env = {"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    cmd = [sys.executable, "-m", "prefixwise", "export", "--ledger", str(db), *flags, "-o", "/dev/stdout"]
    if pipe:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=20)
        data = proc.stdout
    else:
        output = db.parent / "redirected"
        output.touch()
        output.chmod(0o640)
        with output.open("w") as stream:
            proc = subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.PIPE, text=True, timeout=20)
        assert stat.S_IMODE(output.stat().st_mode) == 0o640
        data = output.read_text()
    assert proc.returncode == 0
    check_content(data, flags)


@pytest.mark.parametrize("suffix", ["", "-wal", "-shm", "-journal", ".lock"])
def test_input_and_sidecars_are_not_destinations_even_through_links(tmp_path, suffix):
    # Stand-ins: never replace a live SQLite sidecar, even in the failure case.
    db = tmp_path / "input.db"
    db.write_text("input")
    protected = tmp_path / (db.name + suffix)
    protected.write_text("protected")
    protected.chmod(0o640)
    link = tmp_path / "link"
    link.symlink_to(protected.name)
    alias = tmp_path / "alias"
    os.link(protected, alias)
    for path in (protected, link, alias):
        with pytest.raises(OSError), cli._private_export(path, str(db)) as out:
            out.write("must not appear")
        assert protected.read_text() == "protected" and stat.S_IMODE(protected.stat().st_mode) == 0o640
    alias.unlink()
    with pytest.raises(OSError), cli._private_export(protected, str(db)) as out:
        out.write("must not appear")
    assert protected.read_text() == "protected"


def test_no_dangling_link_or_special_file_write(db):
    dest = db.parent / "out"
    dest.symlink_to("missing")
    assert cli.main(["export", "--ledger", str(db), "-o", str(dest)]) == 2
    assert dest.is_symlink() and not dest.exists()
    dest.unlink()
    os.mkfifo(dest)
    assert cli.main(["export", "--ledger", str(db), "-o", str(dest)]) == 2
    assert stat.S_ISFIFO(dest.stat().st_mode)


def test_reserved_sidecar_names_and_stdout_cannot_overwrite_the_ledger(db):
    lock = Path(str(db) + ".lock")
    assert cli.main(["export", "--ledger", str(db), "-o", str(lock)]) == 2
    assert not lock.exists()
    lock.write_text("untouched")
    for flags in (["-o", "/dev/stdout"], []):
        with lock.open("a") as dest:
            proc = subprocess.run([sys.executable, "-m", "prefixwise", "export", "--ledger", str(db), *flags],
                                  stdout=dest, stderr=subprocess.PIPE, timeout=20,
                                  env={"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")})
        assert proc.returncode == 2 and lock.read_text() == "untouched"


def test_link_cannot_redirect_an_in_progress_export(db):
    first, other, link = [db.parent / name for name in ("first", "other", "link")]
    first.write_text("keep")
    other.write_text("untouched")
    link.symlink_to(first)
    with pytest.raises(OSError), cli._private_export(link, str(db)) as out:
        out.write("private")
        link.unlink()
        link.symlink_to(other)
    assert first.read_text() == "keep" and other.read_text() == "untouched"


def test_no_writes_or_permission_changes_through_descriptor_aliases(db):
    dest, link = db.parent / "other", db.parent / "alias"
    dest.write_text("untouched")
    dest.chmod(0o640)
    with dest.open("r+") as opened:
        link.symlink_to(f"/dev/fd/{opened.fileno()}")
        assert cli.main(["export", "--ledger", str(db), "-o", str(link)]) == 2
    assert stat.S_IMODE(dest.stat().st_mode) == 0o640 and dest.read_text() == "untouched"


def test_new_destination_cannot_replace_a_link_created_during_export(db):
    link = db.parent / "out"
    with pytest.raises(OSError), cli._private_export(link, str(db)) as out:
        out.write("private")
        link.symlink_to(db)
    assert link.is_symlink() and link.samefile(db)
