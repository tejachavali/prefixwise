"""Synthetic ledger upgrades, explicit task corrections and private snapshots."""

import json
import multiprocessing
import sqlite3
import stat
from types import SimpleNamespace

import pytest

from prefixwise import api, auth, cli, ledger, metrics, proxy
from prefixwise.ledger import Ledger
from test_inspect import MARK
from test_outcome_source import run
from test_outcomes import add


def _open_old_ledgers(paths, ready, results):
    errors = []
    for path in paths:
        ready.wait(timeout=30)
        try:
            Ledger(path).close()
        except sqlite3.Error as exc:
            errors.append(str(exc))
    results.put(errors)


def test_concurrent_processes_upgrade_once(tmp_path):
    paths = [str(tmp_path / f"old-{i}.db") for i in range(5)]
    for path in paths:
        Ledger(path).close()
        with sqlite3.connect(path) as conn:
            conn.execute("DROP TABLE IF EXISTS task_history")
            conn.execute("DROP TABLE tasks")
            conn.execute("CREATE TABLE tasks (task_id TEXT PRIMARY KEY, success INTEGER NOT NULL, recorded_at REAL)")
            conn.execute("INSERT INTO tasks VALUES ('example', 1, 123)")
        conn.close()
    ctx = multiprocessing.get_context("spawn")
    ready, results = ctx.Barrier(8), ctx.Queue()
    workers = [ctx.Process(target=_open_old_ledgers, args=(paths, ready, results)) for _ in range(8)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=45)
        assert worker.exitcode == 0
    assert [error for _ in workers for error in results.get(timeout=5)] == []
    for path in paths:
        with sqlite3.connect(path) as conn:
            assert conn.execute("SELECT success, recorded_at, source FROM tasks").fetchall() == [(1, 123, None)]


def test_upgrade_inside_existing_write_transaction(tmp_path, monkeypatch):
    path = str(tmp_path / "old.db")
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE tasks (task_id TEXT PRIMARY KEY, success INTEGER NOT NULL, recorded_at REAL)")

    def already_writing(conn, path):
        conn.execute("UPDATE entries SET cost = cost WHERE 0")
        assert conn.in_transaction
        return 0

    monkeypatch.setattr(ledger, "_scrub_claude_code_ids", already_writing)
    led = Ledger(path)
    assert not led.conn.in_transaction
    led.set_task_outcome(MARK, True, source="test")
    led.close()


def test_replace_reopen_and_resolve_again(tmp_path, capsys):
    path, snapshot = str(tmp_path / "work.db"), str(tmp_path / "private.jsonl")
    led = Ledger(path)
    add(led, MARK, 1, task_success=False)
    led.set_task_outcome(MARK, False, source="ticket")
    original = led.conn.execute("SELECT recorded_at FROM tasks").fetchone()[0]
    led.close()
    args = ["task", MARK, "--ledger", path]
    run(capsys, *args, "--failure", "--source", "ticket")  # idempotent, not a correction
    run(capsys, *args, "--success", "--source", "human", code=2)
    run(capsys, *args, "--replace", "--success", "--source", "human")
    run(capsys, *args, "--replace", "--success", "--source", "human")
    led = Ledger(path)
    assert led.task_outcome_history(MARK) == [{"success": False, "source": "ticket", "recorded_at": original}]
    corrected = led.conn.execute("SELECT recorded_at FROM tasks").fetchone()[0]
    assert metrics.outcomes(led)["tasks_successful"] == 1
    led.close()
    run(capsys, *args, "--unknown", code=2)
    run(capsys, *args, "--replace", "--unknown", "--source", "test", code=2)
    run(capsys, *args, "--replace", "--unknown")
    led = Ledger(path)
    assert led.task_outcome_history(MARK)[1:] == [{"success": True, "source": "human", "recorded_at": corrected}]
    assert metrics.summary(led)["tasks_resolved"] == 0
    result = metrics.outcomes(led)
    assert result["tasks_unresolved"] == 1 and not result["tasks_successful"]
    led.close()
    run(capsys, "export", "--ledger", path, "--with-outcomes", "-o", snapshot)
    assert json.loads(run(capsys, "inspect", snapshot, "--json"))["outcomes"] == [
        {"status": "unknown", "source": "unknown", "tasks": 1}]
    run(capsys, *args, "--success", "--source", "test")
    led = Ledger(path)
    assert metrics.outcomes(led)["tasks_successful"] == 1 and len(led.task_outcome_history(MARK)) == 2
    assert led.prune(0) == 1 and led.task_outcome_history(MARK) == []
    led.close()


def test_replacement_is_atomic_and_rejects_missing_or_ambiguous_tasks():
    led = Ledger()
    add(led, MARK, 1, team="a")
    with pytest.raises(ValueError):
        led.set_task_outcome(MARK, False, replace=True)
    led.set_task_outcome(MARK, True, source="human")
    led.conn.execute("CREATE TRIGGER refuse BEFORE UPDATE ON tasks BEGIN SELECT RAISE(ABORT, 'refused'); END")
    with pytest.raises(sqlite3.IntegrityError):
        led.set_task_outcome(MARK, False, replace=True)
    assert led.task_outcome_history(MARK) == [] and metrics.outcomes(led)["tasks_successful"] == 1
    led.conn.execute("DROP TRIGGER refuse")
    led.set_task_outcome(MARK, False, replace=True)
    assert metrics.outcomes(led)["outcomes"] == [{"status": "failure", "source": "unknown", "tasks": 1}]
    add(led, MARK, 2, team="b")
    with pytest.raises(ValueError):
        led.set_task_outcome(MARK, True, replace=True)
    with pytest.raises(ValueError):
        led.task_outcome_history(MARK)
    assert metrics.outcomes(led)["outcomes"] == [{"status": "unknown", "source": "unknown", "tasks": 1}]


def test_embedded_zero_and_one_are_ledger_values_not_truthiness():
    led = Ledger()
    for i, flag in enumerate((0, 1, False, True)):
        add(led, str(i), 1, task_success=flag)
    for invalid in (0.0, 1.0, "0", "1", 2, -1, []):
        with pytest.raises(ValueError):
            add(led, MARK, 1, task_success=invalid)
    result = metrics.outcomes(led)
    assert result["tasks_successful"] == result["tasks_failed"] == 2 and result["requests_all"] == 4


@pytest.mark.parametrize("route", ["/api/v1/tasks", "/tasks"])
def test_http_source_validation_without_a_server(route):
    led = Ledger()
    add(led, MARK, 1)
    app = SimpleNamespace(ledger=led)
    handler = proxy.make_handler(app)
    rule = auth.route_for("POST", route)
    assert (rule.scope, rule.org) == ("ingest", "refuse")

    def post(org=None, **changes):
        body = {"task_id": MARK, "success": True, **changes}
        if route == "/tasks":
            return handler._task(SimpleNamespace(_org=org, _json=lambda *args: args), body)
        return api.post(app, route, body, org=org)

    assert post(org=MARK, source="test")[0] == 403
    for invalid in ({"source": MARK}, {"source": []}, {"source": None}, {"success": 1}):
        status, payload = post(extra=MARK, **invalid)
        assert status == 400 and MARK not in json.dumps(payload)
    assert metrics.outcomes(led)["tasks_unresolved"] == 1
    assert post(extra={"data": MARK}, replace=True) == (200, {"ok": True, "task_id": MARK, "success": True})
    assert post(extra=MARK, source="test") == (200, {"ok": True, "success": True, "source": "test"})
    assert metrics.outcomes(led)["outcomes"] == [{"status": "success", "source": "test", "tasks": 1}]
    assert post(source="human")[0] == 409
    assert post(success=False, replace=True)[0] == 409  # ignored, never an HTTP correction
    assert metrics.outcomes(led)["tasks_successful"] == 1 and led.task_outcome_history(MARK) == []


@pytest.mark.parametrize("flags", [[], ["--format", "csv"], ["--with-outcomes"], ["--baseline"]])
def test_overwrite_is_private(tmp_path, capsys, flags):
    path, output = str(tmp_path / "work.db"), tmp_path / "output"
    led = Ledger(path)
    add(led, MARK, 1)
    led.close()
    args = ["export", "--ledger", path, *flags, "-o"]
    output.write_text("old")
    output.chmod(0o644)
    run(capsys, *args, str(output))
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    assert output.read_text() != "old"


def test_failed_export_leaves_previous_file_intact(tmp_path, capsys, monkeypatch):
    path, output = str(tmp_path / "work.db"), tmp_path / "private.jsonl"
    led = Ledger(path)
    add(led, MARK, 1)
    led.close()
    output.write_text("keep")

    def failed_write(*args):
        assert output.read_text() == "keep"
        (staged,) = tmp_path.glob("*.tmp")
        assert stat.S_IMODE(staged.stat().st_mode) == 0o600
        raise OSError("write failed")

    monkeypatch.setattr(cli, "_json_line", failed_write)
    run(capsys, "export", "--ledger", path, "--with-outcomes", "-o", str(output), code=2)
    assert output.read_text() == "keep" and not list(tmp_path.glob("*.tmp"))


# What prefixwise 0.19.0 runs. It knows neither tasks.source nor task_history, and may still write this file.
def _outcome_0_19_0(conn, task, success):
    conn.execute("""INSERT INTO tasks (task_id, success, recorded_at) VALUES (?,?,?)
                    ON CONFLICT(task_id) DO UPDATE SET success=excluded.success,
                                                      recorded_at=excluded.recorded_at""", (task, success, 5))


def _prune_0_19_0(conn, cutoff):
    n = conn.execute("DELETE FROM entries WHERE recorded_at < ?", (cutoff,)).rowcount
    conn.execute("DELETE FROM tasks WHERE task_id NOT IN (SELECT task_id FROM entries WHERE task_id IS NOT NULL)")
    return n


@pytest.mark.parametrize("prune", [lambda led: led.prune(60), lambda led: _prune_0_19_0(led.conn, 60)],
                         ids=["this version", "0.19.0"])
def test_retention_never_exposes_another_owners_history_or_source(prune):
    import time

    led = Ledger()
    for task in ("shared", "kept", "reopened"):
        add(led, task, 1, at=1, org="first")
        led.set_task_outcome(task, False, source="human")
        led.set_task_outcome(task, True, source="test", replace=True)
    led.set_task_outcome("reopened", None, replace=True)
    add(led, "shared", 2, at=time.time(), org="second")
    add(led, "kept", 2, at=time.time(), org="first")
    assert prune(led) == 3
    assert led.task_outcome_history("shared") == []
    assert len(led.task_outcome_history("kept")) == 1
    assert led.conn.execute("SELECT task_id FROM task_history").fetchall() == [("kept",)]
    assert led.conn.execute("SELECT source FROM tasks WHERE task_id = 'shared'").fetchone() == (None,)
    assert led.conn.execute("SELECT source FROM tasks WHERE task_id = 'kept'").fetchone() == ("test",)


def test_history_refuses_a_corrupt_source_without_echoing_it():
    led = Ledger()
    add(led, MARK, 1)
    led.set_task_outcome(MARK, True, source="test")
    led.set_task_outcome(MARK, False, replace=True)
    led.conn.execute("UPDATE task_history SET source = ?", (MARK,))
    with pytest.raises(ValueError) as err:
        led.task_outcome_history(MARK)
    assert MARK not in str(err.value)


def test_an_older_writer_cannot_put_its_result_under_a_recorded_source():
    led = Ledger()
    add(led, MARK, 1)
    led.set_task_outcome(MARK, True, source="test")
    recorded = led.conn.execute("SELECT recorded_at FROM tasks").fetchone()[0]
    _outcome_0_19_0(led.conn, MARK, 1)  # it agrees, so the test result still stands
    assert metrics.outcomes(led)["outcomes"] == [{"status": "success", "source": "test", "tasks": 1}]
    led.conn.execute("UPDATE tasks SET recorded_at = ?", (recorded,))
    _outcome_0_19_0(led.conn, MARK, 0)
    assert metrics.outcomes(led)["outcomes"] == [{"status": "failure", "source": "unknown", "tasks": 1}]
    replaced = [{"success": True, "source": "test", "recorded_at": recorded}]
    assert led.task_outcome_history(MARK) == replaced
    _outcome_0_19_0(led.conn, MARK, 1)  # nothing sourced is lost by this one
    assert metrics.outcomes(led)["outcomes"] == [{"status": "success", "source": "unknown", "tasks": 1}]
    assert led.task_outcome_history(MARK) == replaced


def test_a_correction_from_the_same_source_keeps_it_and_is_archived_once():
    led = Ledger()
    add(led, MARK, 1)
    led.set_task_outcome(MARK, True, source="test")
    for success in (False, True, False):
        led.set_task_outcome(MARK, success, source="test", replace=True)
    assert [(h["success"], h["source"]) for h in led.task_outcome_history(MARK)] == [
        (True, "test"), (False, "test"), (True, "test")]
    assert metrics.outcomes(led)["outcomes"] == [{"status": "failure", "source": "test", "tasks": 1}]


def test_an_older_writer_leaves_no_history_for_a_task_without_requests():
    led = Ledger()
    add(led, MARK, 1, at=1, org="first")
    assert led.prune(60) == 1
    led.set_task_outcome(MARK, True, source="test")  # late: its requests have already expired
    _outcome_0_19_0(led.conn, MARK, 0)
    _prune_0_19_0(led.conn, 60)
    add(led, MARK, 1, at=100, org="second")
    assert led.task_outcome_history(MARK) == []


@pytest.mark.parametrize("sourced", [False, True])
def test_pruning_one_owner_of_a_large_shared_task_does_work_in_proportion(sourced):
    def steps(rows):
        led = Ledger()
        for org, at in (("second", 100), ("first", 1)):  # the rows that stay come first, as after an import
            for _ in range(rows):
                add(led, MARK, 1, at=at, org=org)
        led.flush()
        if sourced:
            led.set_task_outcome(MARK, True, source="test")
        count = [0]
        led.conn.set_progress_handler(lambda: count.__setitem__(0, count[0] + 1), 100)
        _prune_0_19_0(led.conn, 60)
        return count[0]

    assert steps(600) < 3 * steps(300)  # about 2 if the work follows the rows, 4 if it follows their square


def test_a_current_ledger_gains_the_guards_once_then_opens_beside_a_busy_writer(tmp_path):
    path = str(tmp_path / "work.db")
    Ledger(path).close()
    with sqlite3.connect(path) as conn:
        for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall():
            conn.execute(f"DROP TRIGGER {name}")
    conn.close()
    Ledger(path).close()
    writer = sqlite3.connect(path, isolation_level=None)
    assert {name for (name,) in writer.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'")} == {
        'tasks_unarchived_change', 'entries_owner_gone', 'task_history_archived'}
    writer.execute("BEGIN IMMEDIATE")
    led = Ledger(path)  # no write lock needed, so this does not wait or fail
    led.close()
    writer.execute("ROLLBACK")
    writer.close()


@pytest.mark.parametrize('recursive', [0, 1])
def test_matching_history_is_not_a_new_archive(monkeypatch, recursive):
    import time

    led = Ledger()
    add(led, 'T', 1)
    led.flush()
    led.conn.execute(f'PRAGMA recursive_triggers={recursive}')
    # A clock can repeat. The second result matches the last history row, but is a new result.
    with monkeypatch.context() as m:
        m.setattr(time, 'time', lambda: 123.)
        led.set_task_outcome('T', True, source='test')
        led.set_task_outcome('T', None, replace=True)
        led.set_task_outcome('T', True, source='test')
    _outcome_0_19_0(led.conn, 'T', 0)
    assert led.conn.execute('SELECT success, source FROM tasks').fetchone() == (0, None)
    assert led.task_outcome_history('T') == [{'success': True, 'source': 'test', 'recorded_at': 123.}] * 2
    # The deliberate same-source path, including earlier next writers, must not double-archive.
    led.set_task_outcome('T', False, source='ticket')
    led.set_task_outcome('T', True, source='ticket', replace=True)
    assert led.conn.execute('SELECT success, source FROM tasks').fetchone() == (1, 'ticket')
    assert len(led.task_outcome_history('T')) == 3
    led.close()


def test_existing_schema_installs_task_guards_atomically(tmp_path, monkeypatch):
    path = str(tmp_path / 'existing.db')
    led = Ledger(path)
    add(led, 'T', 1, at=1, org='first')
    led.set_task_outcome('T', True, source='human')
    led.set_task_outcome('T', False, source='ticket', replace=True)
    led.close()
    # Earlier next already has every column but no triggers. Hold a legacy connection open.
    writer = sqlite3.connect(path, timeout=0)
    for (name,) in writer.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall():
        writer.execute(f'DROP TRIGGER {name}')
    connect = sqlite3.connect

    class Paused(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            result = super().execute(sql, *args, **kwargs)
            if sql.lstrip().startswith('CREATE TRIGGER'):
                assert writer.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall() == []
                with pytest.raises(sqlite3.OperationalError, match='locked'):
                    writer.execute('BEGIN IMMEDIATE')
                raise RuntimeError('interrupt installation')
            return result

    with monkeypatch.context() as m:
        m.setattr(sqlite3, 'connect', lambda *a, **kw: connect(*a, factory=Paused, **kw))
        with pytest.raises(RuntimeError, match='interrupt installation'):
            Ledger(path)
    assert writer.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall() == []
    # No open transaction can be left behind by the failed constructor.
    writer.execute('BEGIN IMMEDIATE')
    writer.rollback()
    led = Ledger(path)
    with writer:
        assert _prune_0_19_0(writer, 10) == 1
    writer.close()
    add(led, 'T', 1, at=30, org='second')
    led.flush()
    assert led.task_outcome_history('T') == []
    led.close()


def test_previously_installed_trigger_is_upgraded_in_place(tmp_path):
    path = str(tmp_path / 'preview.db')
    led = Ledger(path)
    add(led, 'T', 1)
    led.set_task_outcome('T', True, source='human')
    led.close()
    with sqlite3.connect(path) as conn:
        conn.execute('DROP TRIGGER tasks_unarchived_change')
        conn.execute('DROP TRIGGER IF EXISTS task_history_archived')
        # Old builds with this name used a history comparison that could skip a real change.
        conn.execute('CREATE TRIGGER tasks_unarchived_change AFTER UPDATE OF success ON tasks '
                     'WHEN 0 BEGIN SELECT 1; END')
        conn.execute('CREATE TRIGGER unrelated AFTER UPDATE OF success ON tasks BEGIN SELECT 1; END')
    conn.close()
    Ledger(path).close()
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT 1 FROM sqlite_master WHERE name='unrelated'").fetchone()
        _outcome_0_19_0(conn, 'T', 0)
        assert conn.execute('SELECT success, source FROM tasks').fetchall() == [(0, None)]
        assert conn.execute('SELECT success, source FROM task_history').fetchall() == [(1, 'human')]
    conn.close()
