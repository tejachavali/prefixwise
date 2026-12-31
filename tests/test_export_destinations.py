"""Exercise explicit export destinations with synthetic ledgers only."""

import csv
import gzip
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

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
CLI_ENV = {"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"), "PYTHONDONTWRITEBYTECODE": "1"}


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
    cmd = [sys.executable, "-m", "prefixwise", "export", "--ledger", str(db), *flags, "-o", "/dev/stdout"]
    if pipe:
        proc = subprocess.run(cmd, env=CLI_ENV, capture_output=True, text=True, timeout=20)
        data = proc.stdout
    else:
        output = db.parent / "redirected"
        output.touch()
        output.chmod(0o640)
        with output.open("w") as stream:
            proc = subprocess.run(cmd, env=CLI_ENV, stdout=stream, stderr=subprocess.PIPE, text=True, timeout=20)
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
    with protected.open("r+") as stream:
        with pytest.raises(OSError), cli._private_export(f"/dev/fd/{stream.fileno()}", str(db)) as out:
            out.write("must not appear")
    with pytest.raises(OSError), cli._private_export(protected, str(db)) as out:
        out.write("must not appear")
    assert protected.read_text() == "protected"


@pytest.mark.parametrize("kind", ["file", "symlink", "hardlink"])
@pytest.mark.parametrize("suffix", ["/", "/.", "//.//./", "/../out"])
def test_directory_syntax_cannot_overwrite_a_file(db, kind, suffix):
    target = db.parent / "out"
    target.write_bytes(b"keep")
    target.chmod(0o640)
    dest = target if kind == "file" else db.parent / "link"
    if kind == "symlink":
        dest.symlink_to(target.name)
    elif kind == "hardlink":
        os.link(target, dest)
    before, entry = target.stat(), dest.lstat()
    code = cli.main(["export", "--ledger", str(db), "-o", str(dest) + suffix])
    assert target.read_bytes() == b"keep"
    assert os.path.samestat(before, target.stat()) and before.st_mode == target.stat().st_mode
    assert os.path.samestat(entry, dest.lstat()) and entry.st_mode == dest.lstat().st_mode
    assert code == 2


@pytest.mark.parametrize("name", ["missing/", "missing/.", ""])
def test_invalid_paths_do_not_create_files_or_select_the_default_baseline(db, monkeypatch, name):
    monkeypatch.chdir(db.parent)
    baseline = Path(cli.BASELINE_FILE)
    baseline.write_bytes(b"keep")
    baseline.chmod(0o640)
    before = baseline.stat()
    code = cli.main(["export", "--ledger", str(db), "--baseline", "-o", name])
    assert not Path("missing").exists()
    assert baseline.read_bytes() == b"keep"
    assert os.path.samestat(before, baseline.stat()) and before.st_mode == baseline.stat().st_mode
    assert code == 2


@pytest.mark.parametrize("name", ["/dev/stdout/", "/dev/fd/{}/."])
def test_invalid_stream_paths_do_not_write(db, capsys, name):
    output = db.parent / "redirected"
    with output.open("wb") as stream:
        code = cli.main(["export", "--ledger", str(db), "-o", name.format(stream.fileno())])
    assert output.read_bytes() == b"" and not capsys.readouterr().out
    assert code == 2


def test_no_dangling_link_or_directory_write(db):
    dest = db.parent / "out"
    dest.symlink_to("missing")
    assert cli.main(["export", "--ledger", str(db), "-o", str(dest)]) == 2
    assert dest.is_symlink() and not dest.exists()
    assert cli.main(["export", "--ledger", str(db), "-o", str(db.parent)]) == 2


@pytest.mark.skipif(not os.access("/dev/shm", os.W_OK), reason="needs a writable shared-memory filesystem")
def test_regular_shared_memory_export_stays_private(db):
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        output = Path(tmp) / "snapshot"
        for existing in (False, True):
            if existing:
                output.chmod(0o644)
            assert cli.main(["export", "--ledger", str(db), "--with-outcomes", "-o", str(output)]) == 0
            assert stat.S_IMODE(output.stat().st_mode) == 0o600
            check_content(output.read_text(), ["--with-outcomes"])


@pytest.mark.skipif(not os.access("/dev/shm", os.W_OK), reason="needs a writable shared-memory filesystem")
@pytest.mark.parametrize("existing", [False, True])
def test_output_after_symlink_and_dotdot_uses_actual_parent(db, existing):
    with tempfile.TemporaryDirectory(dir="/tmp") as local, tempfile.TemporaryDirectory(dir="/dev/shm") as shared:
        sub = Path(shared) / "sub"
        sub.mkdir()
        mount = Path(local) / "mount"
        mount.symlink_to(sub, target_is_directory=True)
        output = Path(shared) / "report.jsonl"
        if existing:
            output.write_text("old")
            output.chmod(0o644)
        other = Path(local) / output.name
        other.write_text("keep")
        dest = mount / ".." / output.name
        assert cli.main(["export", "--ledger", str(db), "-o", str(dest)]) == 0
        assert stat.S_IMODE(output.stat().st_mode) == 0o600
        check_content(output.read_text(), [])
        assert other.read_text() == "keep"
        assert not list(Path(local).glob("*.tmp")) and not list(Path(shared).glob("*.tmp"))


def check_fifo(db, folder, flags, links):
    fifo = folder / "stream"
    os.mkfifo(fifo)
    fifo.chmod(0o640)
    dest = fifo
    for index in range(links):
        previous, dest = dest, folder / f"link-{index}"
        dest.symlink_to(previous.name)
    assert dest.samefile(fifo)
    before, original = fifo.stat(), dest.lstat()
    with os.fdopen(os.open(fifo, os.O_RDONLY | os.O_NONBLOCK), "rb") as reader:
        assert cli.main(["export", "--ledger", str(db), *flags, "-o", str(dest)]) == 0
        check_content(reader.read().decode(), flags)
    assert os.path.samestat(before, fifo.stat()) and stat.S_IMODE(fifo.stat().st_mode) == 0o640
    assert os.path.samestat(original, dest.lstat()) and original.st_mode == dest.lstat().st_mode
    if links:
        assert os.readlink(dest) == previous.name


@pytest.mark.parametrize("flags", FORMATS)
@pytest.mark.parametrize("links", [0, 1])
def test_named_pipe_keeps_identity_and_permissions(db, flags, links):
    check_fifo(db, db.parent, flags, links)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux allows 40 symlink traversals")
@pytest.mark.parametrize("links", [39, 40])
def test_fifo_at_linux_symlink_limit(db, links):
    check_fifo(db, db.parent.resolve(), [], links)


@pytest.mark.skipif(not os.access("/dev/shm", os.W_OK), reason="needs a writable shared-memory filesystem")
def test_csv_to_linked_shared_memory_pipe(db):
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        check_fifo(db, Path(tmp), ["--format", "csv"], 1)


@pytest.fixture
def mounted_alias(db):
    child = db.parent / "data" / "child"
    child.mkdir(parents=True)
    mount = db.parent / "mount"
    mount.symlink_to(child, target_is_directory=True)
    alias = child.parent / "alias.db"
    alias.symlink_to(db)
    return mount / ".." / alias.name


def test_active_lock_beside_a_ledger_alias_keeps_identity_and_bytes(mounted_alias):
    lock = Path(str(mounted_alias) + ".lock")
    writer = Ledger(str(mounted_alias), writer=True)
    try:
        before, data = lock.stat(), lock.read_bytes()
        code = cli.main(["export", "--ledger", str(mounted_alias), "-o", str(lock)])
        assert os.path.samestat(before, lock.stat()) and before.st_mode == lock.stat().st_mode
        assert lock.read_bytes() == data and code == 2
    finally:
        writer.close()


@pytest.mark.parametrize("resolved", [False, True])
def test_reserved_lock_name_cannot_be_created_or_followed(mounted_alias, resolved):
    base = mounted_alias.resolve() if resolved else mounted_alias
    lock = Path(str(base) + ".lock")
    args = ["export", "--ledger", str(mounted_alias), "-o", str(lock)]
    assert cli.main(args) == 2 and not lock.exists()
    target = base.parent / "other"
    target.write_bytes(b"keep")
    lock.symlink_to(target.name)
    assert cli.main(args) == 2 and lock.is_symlink() and target.read_bytes() == b"keep"


@pytest.mark.parametrize("kind", ["direct", "alias", "resolved"])
def test_link_to_reserved_pipe_is_not_an_export_destination(db, mounted_alias, kind):
    ledger = db if kind == "direct" else mounted_alias
    base = mounted_alias if kind == "alias" else db
    fifo, link = Path(str(base) + ".lock"), base.parent / "stream-out"
    os.mkfifo(fifo)
    link.symlink_to(fifo.name)
    with os.fdopen(os.open(fifo, os.O_RDONLY | os.O_NONBLOCK), "rb") as reader:
        assert cli.main(["export", "--ledger", str(ledger), "-o", str(link)]) == 2
        assert reader.read() == b""


@pytest.mark.skipif(not Path("/bin/bash").exists() or not Path("/usr/bin/gzip").exists(), reason="bash and gzip")
def test_shell_process_substitution_streams_to_gzip(db):
    script = '"$1" -m prefixwise export --ledger "$2" -o >(/usr/bin/gzip -c); code=$?; wait; exit "$code"'
    proc = subprocess.run(["/bin/bash", "-c", script, "export", sys.executable, str(db)],
                          env=CLI_ENV,
                          capture_output=True, timeout=20)
    assert proc.returncode == 0
    check_content(gzip.decompress(proc.stdout).decode(), [])


@pytest.mark.parametrize("prefix", ["/dev/fd", "/proc/self/fd"])
def test_writable_descriptor_uses_current_offset_and_stays_open(db, prefix):
    if not Path(prefix).is_dir():
        pytest.skip("descriptor filesystem not present")
    output = db.parent / "redirected"
    output.write_bytes(b"start" + b"." * 8192)
    output.chmod(0o640)
    with output.open("r+b") as stream:
        stream.seek(5)
        assert cli.main(["export", "--ledger", str(db), "-o", f"{prefix}/{stream.fileno()}"]) == 0
        end = stream.tell()
    data = output.read_bytes()
    assert data[:5] == b"start" and data[end:] == b"." * (8197 - end)
    assert len(data) == 8197 and stat.S_IMODE(output.stat().st_mode) == 0o640
    check_content(data[5:end].decode(), [])
    with output.open("rb") as reader:
        assert cli.main(["export", "--ledger", str(db), "-o", f"{prefix}/{reader.fileno()}"]) == 2
    assert output.read_bytes() == data


def test_reserved_sidecar_names_and_stdout_cannot_overwrite_the_ledger(db):
    lock = Path(str(db) + ".lock")
    assert cli.main(["export", "--ledger", str(db), "-o", str(lock)]) == 2
    assert not lock.exists()
    lock.write_text("untouched")
    for flags in (["-o", "/dev/stdout"], []):
        with lock.open("a") as dest:
            proc = subprocess.run([sys.executable, "-m", "prefixwise", "export", "--ledger", str(db), *flags],
                                  stdout=dest, stderr=subprocess.PIPE, timeout=20,
                                  env=CLI_ENV)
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
