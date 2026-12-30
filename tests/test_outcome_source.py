"""Synthetic task outcomes. No task, request, source detail or owner should reach the reports."""

import json
import sqlite3

import pytest

from prefixwise import metrics, trace_file
from prefixwise.cli import main
from prefixwise.ledger import Ledger
from test_inspect import MARK, row, write
from test_outcomes import add


def run(capsys, *args, code=0):
    assert main(list(args)) == code
    out, err = capsys.readouterr()
    assert MARK not in out + err and "Traceback" not in err
    return out if not code else err


def test_task_to_outcomes_without_ids(tmp_path, capsys):
    path = str(tmp_path / "work.db")
    led = Ledger(path)
    for n in (1, 1, 2, 3, 4, 5):
        add(led, MARK + str(n), 0.5, at=n, team=MARK)
    led.set_task_outcome(MARK + "5", False)
    led.close()
    for n, status, source in ((1, "success", "test"), (2, "failure", "ticket"), (3, "success", "human")):
        msg = run(capsys, "task", MARK + str(n), "--" + status, "--source", source, "--ledger", path)
        assert status in msg and source in msg
    args = ["outcomes", "--ledger", path]
    result = json.loads(run(capsys, *args, "--json"))
    assert result["outcomes"] == [
        {"status": "success", "source": "test", "tasks": 1},
        {"status": "success", "source": "human", "tasks": 1},
        {"status": "failure", "source": "ticket", "tasks": 1},
        {"status": "failure", "source": "unknown", "tasks": 1},
        {"status": "unknown", "source": "unknown", "tasks": 1},
    ]
    assert result["requests_all"] == 6 and result["priced_cost_usd"] == 3
    assert result["tasks_total"] == 5 and result["blockers"] == ["tasks_unresolved"]
    text = run(capsys, *args)
    assert "success (test)" in text and "failure (ticket)" in text and "unknown (unknown)" in text
    window = json.loads(run(capsys, *args, "--until", "3", "--json"))
    assert window["outcomes"] == [result["outcomes"][0], result["outcomes"][2]]
    assert window["cost_per_successful_task_usd"] == 1.5


def test_old_tasks_and_invalid_inputs(tmp_path, capsys):
    path = str(tmp_path / "old.db")
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE tasks(task_id TEXT PRIMARY KEY, success INTEGER NOT NULL, recorded_at REAL)")
        conn.execute("INSERT INTO tasks VALUES (?, 1, 1)", (MARK,))
    led = Ledger(path)
    add(led, MARK, 1)
    for invalid in (None, "false", 1, []):
        with pytest.raises(ValueError):
            led.set_task_outcome(MARK, invalid)
    led.close()
    for source in (MARK, "unknown", "", "TEST"):
        assert run(capsys, "task", MARK, "--failure", "--source", source, "--ledger", path, code=2)
    assert json.loads(run(capsys, "outcomes", "--ledger", path, "--json"))["outcomes"] == [
        {"status": "success", "source": "unknown", "tasks": 1}]


def test_trace_keeps_attempts_but_counts_tasks_once(tmp_path, capsys):
    path = write(tmp_path, row(0, task_id=MARK),
                 row(1, task_id=MARK, task_success=True) | {"task_source": "test"},
                 row(2, task_id=MARK, task_success=True) | {"task_source": "test"},
                 row(3, task_id=MARK + "b", task_success=False), row(4, task_id=MARK + "c"), row(5))
    result = json.loads(run(capsys, "inspect", path, "--json"))
    assert result["graph"]["records"] == 6
    assert result["outcomes"] == [{"status": "success", "source": "test", "tasks": 1},
                                  {"status": "failure", "source": "unknown", "tasks": 1},
                                  {"status": "unknown", "source": "unknown", "tasks": 1}]
    assert "success (test)" in run(capsys, "inspect", path)
    assert MARK not in json.dumps(trace_file.load(path))


@pytest.mark.parametrize("change", [{"task_success": 0}, {"task_source": "human"}, {"team": MARK},
                                    {"task_success": "false"}, {"task_source": [MARK]},
                                    {"task_source": MARK}, {"task_success": 1.0}, {"task_success": 2}])
def test_contradictory_or_malformed_trace_cannot_resolve_task(tmp_path, capsys, change):
    first, other = [row(i, task_id=MARK, task_success=True) | {"task_source": "test"} for i in range(2)]
    for records in ((first, other | change), (other | change, first)):
        path = write(tmp_path, *records)
        result = json.loads(run(capsys, "inspect", path, "--json"))
        assert result["outcomes"] == [{"status": "unknown", "source": "unknown", "tasks": 1}]
        assert "unknown (unknown)" in run(capsys, "inspect", path)


def test_sourced_labels_are_idempotent_not_last_writer_wins(tmp_path, capsys):
    path = str(tmp_path / "work.db")
    led = Ledger(path)
    add(led, MARK, 1)
    led.close()
    args = ["task", MARK, "--ledger", path]
    for _ in range(2):
        run(capsys, *args, "--failure", "--source", "ticket")
    for flags in (["--success"], ["--success", "--source", "ticket"], ["--failure", "--source", "test"],
                  ["--success", "--source", "test", "--source", "ticket"]):
        assert run(capsys, *args, *flags, code=2)
    result = json.loads(run(capsys, "outcomes", "--ledger", path, "--json"))
    assert result["outcomes"] == [{"status": "failure", "source": "ticket", "tasks": 1}]


def test_snapshot_is_opt_in_and_does_not_change_request_history(tmp_path, capsys):
    path, snapshot = str(tmp_path / "work.db"), str(tmp_path / "snapshot.jsonl")
    led = Ledger(path)
    add(led, MARK, 1)
    add(led, MARK, 1)
    led.close()
    run(capsys, "task", MARK, "--success", "--source", "human", "--ledger", path)
    args = ["export", "--ledger", path]
    run(capsys, *args, "-o", snapshot)
    assert json.loads(run(capsys, "inspect", snapshot, "--json"))["outcomes"][0]["status"] == "unknown"
    assert run(capsys, *args, "--with-outcomes", code=2)
    run(capsys, *args, "--with-outcomes", "-o", snapshot)
    inspected = json.loads(run(capsys, "inspect", snapshot, "--json"))
    assert inspected["outcomes"] == [{"status": "success", "source": "human", "tasks": 1}]
    assert inspected["graph"]["records"] == 2
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(task_success) FROM entries").fetchone() == (0,)


def test_malformed_labels_are_not_successes_or_failures(tmp_path, capsys):
    path = str(tmp_path / "work.db")
    led = Ledger(path)
    add(led, MARK, 1)
    led.set_task_outcome(MARK, True, source="test")
    led.conn.execute("UPDATE tasks SET source = ?", (MARK,))
    led.conn.commit()
    result = metrics.outcomes(led)
    assert result["tasks_unresolved"] == 1 and not result["tasks_successful"]
    assert result["cost_per_successful_task_usd"] is None
    led.close()
    assert "unknown (unknown)" in run(capsys, "outcomes", "--ledger", path)


def test_legacy_api_writers_report_conflicts_without_a_server():
    from types import SimpleNamespace

    from prefixwise import api, proxy

    led = Ledger()
    add(led, MARK, 1)
    led.set_task_outcome(MARK, False, source="human")
    app = SimpleNamespace(ledger=led)
    handler = proxy.make_handler(app)
    body = {"task_id": MARK, "success": True}
    for status, result in (api.post(app, "/api/v1/tasks", body),
                           handler._task(SimpleNamespace(_org=None, _json=lambda *args: args), body)):
        assert status == 409 and MARK not in json.dumps(result)
    assert metrics.outcomes(led)["tasks_failed"] == 1


def test_reading_pre_source_ledger_never_migrates_it(tmp_path, capsys):
    path = str(tmp_path / "saved.db")
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE tasks(task_id TEXT PRIMARY KEY, success INTEGER NOT NULL, recorded_at REAL)")
        conn.execute("CREATE TABLE entries(task_id TEXT, error TEXT, cost REAL, recorded_at REAL, task_success INTEGER)")
        conn.execute("INSERT INTO tasks VALUES (?, 1, 1)", (MARK,))
        conn.execute("INSERT INTO entries VALUES (?, NULL, 1, 1, NULL)", (MARK,))
    before = (tmp_path / "saved.db").read_bytes()
    result = json.loads(run(capsys, "outcomes", "--ledger", path, "--json"))
    assert result["outcomes"] == [{"status": "success", "source": "unknown", "tasks": 1}]
    assert (tmp_path / "saved.db").read_bytes() == before


def test_mixed_scope_never_attaches_a_source_even_in_a_filtered_snapshot(tmp_path, capsys):
    path, snapshot = str(tmp_path / "work.db"), str(tmp_path / "snapshot.jsonl")
    led = Ledger(path)
    add(led, MARK, 1, at=1, team="one")
    add(led, MARK, 1, at=2, team="two")
    led.set_task_outcome(MARK, True, source="test")
    result = metrics.outcomes(led, since=2)
    assert result["tasks_mixed_scope"] == result["tasks_successful"] == 1  # existing label counts
    assert result["outcomes"] == [{"status": "unknown", "source": "unknown", "tasks": 1}]
    led.close()
    run(capsys, "export", "--ledger", path, "--since", "2", "--with-outcomes", "-o", snapshot)
    assert json.loads(run(capsys, "inspect", snapshot, "--json"))["outcomes"] == result["outcomes"]


def test_source_alone_is_not_a_result_and_no_alias_can_override_an_explicit_result(tmp_path, capsys):
    path = write(tmp_path, row(0, task_id=MARK) | {"task_source": "human"},
                 row(1, task_id=MARK + "b", task_success=True) | {"task_source": "test", "task_status": "failure"},
                 row(2, task_id=MARK + "c", task_success=False) | {"task_source": "test", "task_outcome_source": MARK})
    assert json.loads(run(capsys, "inspect", path, "--json"))["outcomes"] == [
        {"status": "unknown", "source": "human", "tasks": 1},
        {"status": "unknown", "source": "unknown", "tasks": 2}]


@pytest.mark.parametrize("source", ["test", "ticket", "human", None])
@pytest.mark.parametrize("success,status", [(True, "success"), (False, "failure"), (None, "unknown")])
def test_explicit_trace_results_only(tmp_path, capsys, source, success, status):
    data = row(task_id=MARK, task_success=success, status=200) | {"task_source": source}
    path = write(tmp_path, data)
    result = json.loads(run(capsys, "inspect", path, "--json"))
    assert result["outcomes"] == [{"status": status, "source": source or "unknown", "tasks": 1}]


def test_task_labels_are_current_even_when_prior_attempts_disagree(tmp_path, capsys):
    path, snapshot = str(tmp_path / "work.db"), str(tmp_path / "snapshot.jsonl")
    led = Ledger(path)
    for success in (True, False, True):
        add(led, MARK, 1, task_success=success)
    add(led, MARK + "b", 1, task_success=True)
    led.set_task_outcome(MARK + "b", False)
    add(led, MARK + "c", 1)
    led.set_task_outcome(MARK + "c", True, source="test")
    result = metrics.outcomes(led)
    report = metrics.summary(led)
    assert result["tasks_resolved"] == report["tasks_resolved"] == 3
    assert result["tasks_successful"] == report["tasks_successful"] == 2
    assert result["requests_all"] == result["priced_cost_usd"] == 5
    assert result["cost_per_successful_task_usd"] == report["cost_per_successful_task_usd"] == 2.5
    led.close()
    run(capsys, "export", "--ledger", path, "--with-outcomes", "-o", snapshot)
    assert json.loads(run(capsys, "inspect", snapshot, "--json"))["outcomes"] == result["outcomes"]
