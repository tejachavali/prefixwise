"""Upgrade, fresh-install, live-serve, interrupted-open and rollback checks from 0.19.0 to 0.20.0.

Covers both offline schema-15 fixtures (always run, no git history or network required) and
end-to-end cross-version runs against the real v0.19.0 tree from git history (skipped when the
checkout has no v0.19.0 tag, as in a shallow clone or an sdist; test_outcome_corrections.py runs
0.19.0's own SQL there). No API keys or external network calls are used.
"""

from __future__ import annotations

import csv
import io
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import pytest

from prefixwise import metrics
from prefixwise.cli import main
from prefixwise.collector import Collector
from prefixwise.fingerprint import fingerprint_blocks
from prefixwise.ledger import _MIGRATIONS, SCHEMA_VERSION, Ledger, LedgerEntry
from prefixwise.pricing import PriceTable
from prefixwise.records import TurnRecord

REPO_ROOT = Path(__file__).resolve().parent.parent
NEXT_SRC = REPO_ROOT / "src"

# Exact schema-15 columns present in published 0.19.0 (all _MIGRATIONS except schema 16-18 columns).
NEW_SCHEMA_COLS = ("cache_write_12h_tokens", "tag", "ttft_ms")
SCHEMA_15_MIGRATIONS = {k: v for k, v in _MIGRATIONS.items() if k not in NEW_SCHEMA_COLS}
ROLLBACK_TRIGGERS = {"task_history_archived", "tasks_unarchived_change", "entries_owner_gone"}

# Synthetic 12-row dataset matching what 0.19.0 `serve --mock` produces across OpenAI and Anthropic:
# 3 tasks (2 success, 1 failure), 4 avoidable miss causes, 3 hits, 4 first_writes, 1 model_switch.
_T0 = 1_798_736_151.0
_SYNTHETIC_ROWS = [
    ("sess-hits", "agent-coder", "openai", "gpt-5.6-luna", "first_write", 1, 2000, 0, 0, 0.0,
     "task-ok-hits", "req-01", 2, 0.000401, "chat", 2000, 0, "no prior request in session", None, None,
     0.0, 0.0004, 0.0, 0.000001, None),
    ("sess-hits", "agent-coder", "openai", "gpt-5.6-luna", "none", None, 2000, 2000, 0, 0.0,
     "task-ok-hits", "req-02", 2, 0.000041, "chat", 0, 0, "cache hit", None, None,
     0.00004, 0.0, 0.0, 0.000001, None),
    ("sess-hits", "agent-coder", "openai", "gpt-5.6-luna", "none", None, 2000, 2000, 0, 0.0,
     "task-ok-hits", "req-03", 2, 0.000041, "chat", 0, 0, "cache hit", None, None,
     0.00004, 0.0, 0.0, 0.000001, None),
    ("sess-misses", "agent-coder", "openai", "gpt-5.6-luna", "first_write", 1, 2000, 0, 0, 0.0,
     "task-fail-misses", "req-04", 2, 0.000401, "chat", 2000, 0, "no prior request in session", None, None,
     0.0, 0.0004, 0.0, 0.000001, None),
    ("sess-misses", "agent-coder", "openai", "gpt-5.6-luna", "tool_reserialize", 0, 2000, 0, 2000, 0.00036,
     "task-fail-misses", "req-05", 2, 0.000401, "chat", 2000, 0, "tools reordered", "tools", 0,
     0.0, 0.0004, 0.0, 0.000001, None),
    ("sess-misses", "agent-coder", "openai", "gpt-5.6-luna", "volatile_system", 0, 2000, 0, 2000, 0.00036,
     "task-fail-misses", "req-06", 2, 0.000401, "chat", 2000, 0, "timestamp changed in system[0]", "system", 4,
     0.0, 0.0004, 0.0, 0.000001, None),
    ("sess-misses", "agent-coder", "openai", "gpt-5.6-luna", "history_edit", 0, 2000, 0, 2000, 0.00036,
     "task-fail-misses", "req-07", 2, 0.000401, "chat", 2000, 0, "messages[5] rewritten", "messages", 5,
     0.0, 0.0004, 0.0, 0.000001, "estimate"),
    ("sess-anth", "agent-reviewer", "anthropic", "claude-haiku-5-5", "first_write", 1, 2000, 0, 0, 0.0,
     "task-ok-anthropic", "req-08", 2, 0.0002, "messages", 2000, 0, "no prior request in session", None, None,
     0.0, 0.0002, 0.0, 0.000001, None),
    ("sess-anth", "agent-reviewer", "anthropic", "claude-haiku-5-5", "breakpoint_misplaced", 0, 2000, 0, 2000, 0.00018,
     "task-ok-anthropic", "req-09", 2, 0.0002, "messages", 2000, 0, "no cache_control marker", None, None,
     0.0, 0.0002, 0.0, 0.000001, None),
    ("sess-anth", "agent-reviewer", "anthropic", "claude-haiku-5-5", "first_write", 1, 2000, 0, 0, 0.0,
     "task-ok-anthropic", "req-10", 2, 0.000251, "messages", 0, 2000, "first marked write", None, None,
     0.0, 0.0, 0.00025, 0.000001, None),
    ("sess-anth", "agent-reviewer", "anthropic", "claude-haiku-5-5", "none", None, 2000, 2000, 0, 0.0,
     "task-ok-anthropic", "req-11", 2, 0.000021, "messages", 0, 0, "cache hit", None, None,
     0.00002, 0.0, 0.0, 0.000001, None),
    ("sess-anth", "agent-reviewer", "anthropic", "claude-sonnet-5-5", "model_switch", 1, 2000, 0, 0, 0.0,
     "task-ok-anthropic", "req-12", 2, 0.00501, "messages", 0, 2000, "switched model", None, None,
     0.0, 0.0, 0.005, 0.00001, None),
]
_SYNTHETIC_TASKS = [
    ("task-fail-misses", 0, _T0 + 20.0),
    ("task-ok-anthropic", 1, _T0 + 21.0),
    ("task-ok-hits", 1, _T0 + 19.0),
]


def _clean_env(pythonpath: Path | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PREFIXWISE_")}
    if pythonpath is not None:
        env["PYTHONPATH"] = str(pythonpath)
    return env


def _create_schema_15_ledger(path: Path) -> Path:
    """Create a schema-15 SQLite ledger matching published 0.19.0 DDL and populated with synthetic traffic."""
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(
        """CREATE TABLE entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT, agent_id TEXT, provider TEXT, model TEXT,
            cause TEXT, legit INTEGER, prompt_tokens INTEGER,
            cached_tokens INTEGER, avoidable_tokens INTEGER,
            avoidable_cost REAL, task_success INTEGER,
            native_reason TEXT, classifier_version TEXT
        )"""
    )
    for col, typ in SCHEMA_15_MIGRATIONS.items():
        conn.execute(f"ALTER TABLE entries ADD COLUMN {col} {typ}")
    conn.execute("CREATE INDEX entries_task ON entries(task_id)")
    conn.execute("CREATE INDEX entries_request ON entries(request_id)")
    conn.execute("CREATE INDEX entries_session ON entries(session_id)")
    conn.execute("CREATE INDEX entries_time ON entries(recorded_at)")
    conn.execute("CREATE TABLE tasks (task_id TEXT PRIMARY KEY, success INTEGER NOT NULL, recorded_at REAL)")

    for i, row in enumerate(_SYNTHETIC_ROWS):
        (sid, aid, prov, model, cause, legit, pt, ct, av, avc, tid, rid, comp, cost, api,
         unc, cw, ev, drole, didx, c_read, c_in, c_write, c_out, rbasis) = row
        conn.execute(
            """INSERT INTO entries (
                session_id, agent_id, provider, model, cause, legit, prompt_tokens, cached_tokens,
                avoidable_tokens, avoidable_cost, task_success, native_reason, classifier_version,
                task_id, request_id, completion_tokens, fixes, cost, price_as_of, recorded_at,
                status, error, api, stream, uncached_tokens, cache_write_tokens, latency_ms,
                overhead_ms, gap_seconds, evidence, secondary_causes, divergence_role, divergence_index,
                schema_version, cost_cache_read, cost_input, cost_cache_write, cost_output,
                rebuild_basis, team, org, project, edge
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, '2.0',
                ?, ?, ?, NULL, ?, '2026-12-14', ?,
                200, NULL, ?, 0, ?, ?, 12.0,
                1.0, ?, ?, NULL, ?, ?,
                15, ?, ?, ?, ?,
                ?, 'platform', 'acme', 'upgrade-test', 'prefixwise-proxy/0.19.0'
            )""",
            (sid, aid, prov, model, cause, legit, pt, ct, av, avc,
             tid, rid, comp, cost, _T0 + i * 0.01,
             api, unc, cw, None if cause == "first_write" else 0.5, ev, drole, didx,
             c_read, c_in, c_write, c_out, rbasis),
        )
    conn.executemany("INSERT INTO tasks (task_id, success, recorded_at) VALUES (?, ?, ?)", _SYNTHETIC_TASKS)
    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    return path


def _extract_0_19_0_src(tmp_path: Path) -> Path:
    """Extract the real v0.19.0 package source from git history, skipping if git history is unavailable."""
    out = tmp_path / "src_0_19_0"
    out.mkdir(exist_ok=True)
    try:
        archive = subprocess.run(
            ["git", "archive", "--format=tar", "v0.19.0", "src/prefixwise"],
            cwd=REPO_ROOT, capture_output=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("v0.19.0 git tag is not available in this checkout")
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tf:
        tf.extractall(out, filter="data") if sys.version_info >= (3, 12) else tf.extractall(out)
    src = out / "src"
    assert (src / "prefixwise" / "ledger.py").is_file()
    return src


def _run_py_cli(src_dir: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "prefixwise", *args],
        capture_output=True, text=True, env=_clean_env(src_dir),
    )


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_health(port: int, timeout: float = 10.0) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    last_err = None
    while time.monotonic() < deadline:
        try:
            with opener.open(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if r.status == 200:
                    return json.loads(r.read())
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(0.05)
    raise RuntimeError(f"serve on 127.0.0.1:{port} did not become healthy: {last_err}")


def _post_json(port: int, path: str, body: dict, headers: dict) -> tuple[int, dict]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with opener.open(req, timeout=10) as r:
        return r.status, json.loads(r.read())


def _oai_tools(names: list[str]) -> list[dict]:
    return [{
        "type": "function",
        "function": {
            "name": n,
            "description": f"Synthetic tool {n}.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    } for n in names]


def _send_synthetic_traffic(port: int) -> None:
    """Send 12 deterministic synthetic requests (OpenAI + Anthropic, hits + 4 avoidable causes + model_switch)."""
    big_sys = "You are a synthetic coding agent. " + ("Follow deterministic cache rules carefully. " * 260)
    tools_a = _oai_tools(["read", "write", "grep", "bash"])
    tools_b = _oai_tools(["bash", "grep", "write", "read"])

    h1 = {
        "Authorization": "Bearer dummy-no-key",
        "X-Prefixwise-Session-Id": "sess-hits",
        "X-Prefixwise-Agent-Id": "agent-coder",
        "X-Prefixwise-Task-Id": "task-ok-hits",
        "X-Prefixwise-Team": "platform",
        "X-Prefixwise-Org": "acme",
        "X-Prefixwise-Project": "upgrade-test",
    }
    m1 = [{"role": "system", "content": big_sys}, {"role": "user", "content": "Turn 1"}]
    _post_json(port, "/v1/chat/completions", {"model": "gpt-5.6-luna", "tools": tools_a, "messages": m1}, h1)
    m1 = m1 + [{"role": "assistant", "content": "A1"}, {"role": "user", "content": "Turn 2"}]
    _post_json(port, "/v1/chat/completions", {"model": "gpt-5.6-luna", "tools": tools_a, "messages": m1}, h1)
    m1 = m1 + [{"role": "assistant", "content": "A2"}, {"role": "user", "content": "Turn 3"}]
    _post_json(port, "/v1/chat/completions", {"model": "gpt-5.6-luna", "tools": tools_a, "messages": m1}, h1)

    h2 = {**h1, "X-Prefixwise-Session-Id": "sess-misses", "X-Prefixwise-Task-Id": "task-fail-misses"}
    sys_t1 = big_sys + " Current time: 2026-12-31T09:00:00Z."
    sys_t2 = big_sys + " Current time: 2026-12-31T09:01:00Z."
    m2 = [{"role": "system", "content": sys_t1}, {"role": "user", "content": "Original step 1"}]
    _post_json(port, "/v1/chat/completions", {"model": "gpt-5.6-luna", "tools": tools_a, "messages": m2}, h2)
    m2 = m2 + [{"role": "assistant", "content": "S1"}, {"role": "user", "content": "Step 2"}]
    _post_json(port, "/v1/chat/completions", {"model": "gpt-5.6-luna", "tools": tools_b, "messages": m2}, h2)
    m2_t3 = [{"role": "system", "content": sys_t2}, *m2[1:],
             {"role": "assistant", "content": "S2"}, {"role": "user", "content": "Step 3"}]
    _post_json(port, "/v1/chat/completions", {"model": "gpt-5.6-luna", "tools": tools_b, "messages": m2_t3}, h2)
    m2_t4 = [{"role": "system", "content": sys_t2}, {"role": "user", "content": "REWRITTEN step 1"},
             *m2_t3[2:], {"role": "assistant", "content": "S3"}, {"role": "user", "content": "Step 4"}]
    _post_json(port, "/v1/chat/completions", {"model": "gpt-5.6-luna", "tools": tools_b, "messages": m2_t4}, h2)

    h3 = {
        "x-api-key": "dummy-no-key",
        "anthropic-version": "2023-06-01",
        "X-Prefixwise-Session-Id": "sess-anth",
        "X-Prefixwise-Agent-Id": "agent-reviewer",
        "X-Prefixwise-Task-Id": "task-ok-anthropic",
        "X-Prefixwise-Team": "platform",
        "X-Prefixwise-Org": "acme",
        "X-Prefixwise-Project": "upgrade-test",
    }
    am = [{"role": "user", "content": "Review A"}]
    _post_json(port, "/v1/messages", {"model": "claude-haiku-5-5", "max_tokens": 64, "system": big_sys, "messages": am}, h3)
    am = am + [{"role": "assistant", "content": "Ok"}, {"role": "user", "content": "Check edge"}]
    _post_json(port, "/v1/messages", {"model": "claude-haiku-5-5", "max_tokens": 64, "system": big_sys, "messages": am}, h3)
    cc = {"cache_control": {"type": "ephemeral"}}
    asys = [{"type": "text", "text": big_sys, **cc}]
    am = am + [{"role": "assistant", "content": "Ok"}, {"role": "user", "content": "Verify"}]
    _post_json(port, "/v1/messages", {
        "model": "claude-haiku-5-5", "max_tokens": 64, "system": asys,
        "messages": am[:-1] + [{"role": "user", "content": [{"type": "text", "text": "Verify", **cc}]}],
    }, h3)
    am = am + [{"role": "assistant", "content": "Pass"}, {"role": "user", "content": "Final"}]
    _post_json(port, "/v1/messages", {
        "model": "claude-haiku-5-5", "max_tokens": 64, "system": asys,
        "messages": am[:-1] + [{"role": "user", "content": [{"type": "text", "text": "Final", **cc}]}],
    }, h3)
    am = am + [{"role": "assistant", "content": "Done"}, {"role": "user", "content": "Sonnet check"}]
    _post_json(port, "/v1/messages", {
        "model": "claude-sonnet-5-5", "max_tokens": 64, "system": asys,
        "messages": am[:-1] + [{"role": "user", "content": [{"type": "text", "text": "Sonnet check", **cc}]}],
    }, h3)


def _start_serve(src_dir: Path, ledger: Path) -> tuple[subprocess.Popen, int]:
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "prefixwise", "serve", "--mock",
         "--host", "127.0.0.1", "--port", str(port), "--ledger", str(ledger)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=_clean_env(src_dir),
    )
    _wait_health(port)
    return proc, port


def _stop_serve(proc: subprocess.Popen) -> tuple[int, str]:
    proc.send_signal(signal.SIGTERM)
    _, err = proc.communicate(timeout=10)
    return proc.returncode, err


# -- Offline schema-15 upgrade, fresh install, lock contention and interrupted-open tests -----------------------------


def test_outcomes_reads_schema_15_without_migrating_and_register_requires_migration(tmp_path, capsys):
    assert SCHEMA_VERSION == 18
    db = _create_schema_15_ledger(tmp_path / "v15.db")
    before = db.read_bytes()

    # `outcomes` opens read-only: must succeed on schema 15 and never touch the file.
    assert main(["outcomes", "--ledger", str(db), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert db.read_bytes() == before
    assert out["tasks_total"] == out["tasks_resolved"] == 3
    assert out["tasks_successful"] == 2 and out["tasks_failed"] == 1
    assert out["requests_all"] == out["requests_priced"] == 12
    assert out["blockers"] == []
    assert out["outcomes"] == [
        {"status": "success", "source": "unknown", "tasks": 2},
        {"status": "failure", "source": "unknown", "tasks": 1},
    ]
    assert out["priced_cost_usd"] == pytest.approx(sum(r[13] for r in _SYNTHETIC_ROWS))
    assert out["cost_per_successful_task_usd"] == pytest.approx(out["priced_cost_usd"] / 2)

    # `export --register` also opens read-only, and refuses an unmigrated schema-15 ledger.
    reg = tmp_path / "registry"
    reg.mkdir()
    assert main(["export", "--ledger", str(db), "--register", "pre-mig", "--registry", str(reg)]) == 2
    assert "registration requires a current Prefixwise ledger" in capsys.readouterr().err
    assert db.read_bytes() == before

    # Once any normal command opens and migrates the ledger to schema 16, registration succeeds.
    assert main(["report", "--ledger", str(db), "--json"]) == 0
    capsys.readouterr()
    assert main(["export", "--ledger", str(db), "--register", "post-mig", "--registry", str(reg)]) == 0
    assert "registered post-mig" in capsys.readouterr().err


def test_schema_15_upgrade_preserves_rows_tokens_costs_causes_and_migrates_in_place(tmp_path, capsys):
    db = _create_schema_15_ledger(tmp_path / "upgrade.db")

    # Capture pre-upgrade SQLite rows (all 64 schema-15 columns) before opening with 0.20.0.
    with sqlite3.connect(db) as conn:
        cur = conn.execute("SELECT * FROM entries ORDER BY id")
        cols_before = [d[0] for d in cur.description]
        rows_before = [dict(zip(cols_before, r)) for r in cur.fetchall()]
    assert len(cols_before) == 64 and not (set(NEW_SCHEMA_COLS) & set(cols_before))

    # Open with 0.20.0 via report (triggers schema 15 -> 18 migration in place).
    assert main(["report", "--ledger", str(db)]) == 0
    report_txt = capsys.readouterr().out
    assert report_txt.startswith("What to change first\n")
    assert "Compare after fix" in report_txt
    # Dollar-cost ranking puts $0.0004 causes ahead of $0.0002 breakpoint_misplaced (CHANGELOG: What to change first).
    assert report_txt.index("Earlier messages were rewritten") < report_txt.index("The cache breakpoint is missing")

    assert main(["report", "--ledger", str(db), "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["summary"]["requests"] == 12
    assert rep["summary"]["prompt_tokens"] == 24_000
    assert rep["summary"]["cached_tokens"] == 6_000
    assert rep["summary"]["avoidable_tokens"] == 8_000
    assert rep["summary"]["tasks"] == {"resolved": 3, "successful": 2}
    assert rep["summary"]["cost"] == pytest.approx(sum(r[13] for r in _SYNTHETIC_ROWS))
    assert rep["summary"]["avoidable_cost"] == pytest.approx(sum(r[9] for r in _SYNTHETIC_ROWS))
    assert rep["summary"]["cost_per_successful_task"] == pytest.approx(rep["summary"]["cost"] / 2)
    assert rep["ttft"] == {}
    assert {"first", "covers", "cached_count_missing", "impossible_counts"} <= set(rep["findings"])
    assert rep["findings"]["first"]["ranked_by"] == "cost"
    for item in rep["findings"]["waste"]:
        assert {"example", "requests_avoidable", "requests_avoidable_priced"} <= set(item)

    # `fixes` keeps exact avoidable tokens, costs, and proxy toggles.
    assert main(["fixes", "--ledger", str(db), "--json"]) == 0
    fixes = json.loads(capsys.readouterr().out)
    by_cause = {r["cause"]: r for r in fixes["recommendations"]}
    assert set(by_cause) == {"tool_reserialize", "volatile_system", "history_edit", "breakpoint_misplaced"}
    assert by_cause["tool_reserialize"]["proxy_toggle"] == "canonical_tools"
    assert by_cause["breakpoint_misplaced"]["proxy_toggle"] == "auto_breakpoints"
    assert all(r["predicted_savings_tokens"] == 2000 for r in by_cause.values())

    # `export` JSONL & CSV keep every row and every schema-15 column identically, adding only schema 16-18 NULLs.
    jsonl_out, csv_out, wo_out = tmp_path / "exp.jsonl", tmp_path / "exp.csv", tmp_path / "exp-wo.jsonl"
    assert main(["export", "--ledger", str(db), "-o", str(jsonl_out)]) == 0
    assert main(["export", "--ledger", str(db), "--format", "csv", "-o", str(csv_out)]) == 0
    assert main(["export", "--ledger", str(db), "--with-outcomes", "-o", str(wo_out)]) == 0
    capsys.readouterr()

    exported = [json.loads(line) for line in jsonl_out.read_text().splitlines()]
    assert len(exported) == len(rows_before) == 12
    for before_row, after_row in zip(rows_before, exported):
        for col in NEW_SCHEMA_COLS:
            assert after_row[col] is None
        assert after_row["schema_version"] == 15
        assert {k: v for k, v in after_row.items() if k not in NEW_SCHEMA_COLS} == before_row

    csv_rows = list(csv.DictReader(csv_out.open()))
    assert len(csv_rows) == 12
    assert all(all(r[col] == "" for col in NEW_SCHEMA_COLS) for r in csv_rows)

    # `--with-outcomes` attaches current task outcomes with source=None without rewriting entries.task_success.
    wo_rows = [json.loads(line) for line in wo_out.read_text().splitlines()]
    expected_ok = {"task-ok-hits": 1, "task-fail-misses": 0, "task-ok-anthropic": 1}
    assert all(r["task_success"] == expected_ok[r["task_id"]] and r["task_source"] is None for r in wo_rows)
    assert main(["inspect", str(wo_out), "--json"]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["outcomes"] == [
        {"status": "success", "source": "unknown", "tasks": 2},
        {"status": "failure", "source": "unknown", "tasks": 1},
    ]

    # Verify schema 18 tables, columns, and rollback-safety triggers are now present in SQLite.
    with sqlite3.connect(db) as conn:
        entry_cols = {r[1] for r in conn.execute("PRAGMA table_info(entries)")}
        assert set(NEW_SCHEMA_COLS) <= entry_cols
        assert "source" in {r[1] for r in conn.execute("PRAGMA table_info(tasks)")}
        assert conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='task_history'").fetchone()
        triggers = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}
        assert ROLLBACK_TRIGGERS <= triggers
        assert conn.execute("SELECT COUNT(task_success) FROM entries").fetchone() == (0,)
        assert conn.execute("SELECT task_id, success, source FROM tasks ORDER BY task_id").fetchall() == [
            ("task-fail-misses", 0, None),
            ("task-ok-anthropic", 1, None),
            ("task-ok-hits", 1, None),
        ]

    # `report --before` handles a saved 0.19.0-shape JSON report (lacking `covers`, `first`, `requests_avoidable_priced`).
    legacy_report = {
        "summary": rep["summary"],
        "by": rep["by"],
        "rows": rep["rows"],
        "findings": {
            k: (
                [{wk: wv for wk, wv in w.items() if wk not in ("example", "requests_avoidable", "requests_avoidable_priced")}
                 for w in v]
                if k == "waste" else
                [{ek: ev for ek, ev in e.items() if ek != "ended_by"} for e in v]  # new in #429
                if k == "history_edits" else v
            )
            for k, v in rep["findings"].items()
            if k not in ("first", "covers", "cached_count_missing", "impossible_counts", "edit_batching")
        },
    }
    before_json = tmp_path / "report-0.19.0.json"
    before_json.write_text(json.dumps(legacy_report))
    assert main(["report", "--ledger", str(db), "--before", str(before_json)]) == 0
    cmp_out = capsys.readouterr().out
    assert "Compare after fix" in cmp_out and "times not recorded" in cmp_out


def test_fresh_install_creates_schema_18_and_supports_all_commands(tmp_path):
    db = tmp_path / "fresh.db"
    proc, port = _start_serve(NEXT_SRC, db)
    try:
        _send_synthetic_traffic(port)
        time.sleep(0.3)
    finally:
        rc, _ = _stop_serve(proc)
        assert rc == 0

    for tid, flag, src in [
        ("task-ok-hits", "--success", "test"),
        ("task-fail-misses", "--failure", "ticket"),
        ("task-ok-anthropic", "--success", "human"),
    ]:
        r = _run_py_cli(NEXT_SRC, "task", tid, flag, "--source", src, "--ledger", str(db))
        assert r.returncode == 0, r.stderr

    r_rep = _run_py_cli(NEXT_SRC, "report", "--ledger", str(db), "--json")
    r_fix = _run_py_cli(NEXT_SRC, "fixes", "--ledger", str(db), "--json")
    r_out = _run_py_cli(NEXT_SRC, "outcomes", "--ledger", str(db), "--json")
    wo = tmp_path / "fresh-wo.jsonl"
    r_exp = _run_py_cli(NEXT_SRC, "export", "--ledger", str(db), "--with-outcomes", "-o", str(wo))
    r_ins = _run_py_cli(NEXT_SRC, "inspect", str(wo), "--json")
    assert all(r.returncode == 0 for r in (r_rep, r_fix, r_out, r_exp, r_ins))

    assert json.loads(r_rep.stdout)["summary"]["requests"] == 12
    assert json.loads(r_out.stdout)["outcomes"] == [
        {"status": "success", "source": "test", "tasks": 1},
        {"status": "success", "source": "human", "tasks": 1},
        {"status": "failure", "source": "ticket", "tasks": 1},
    ]
    assert json.loads(r_ins.stdout)["outcomes"] == json.loads(r_out.stdout)["outcomes"]
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT DISTINCT schema_version FROM entries").fetchall() == [(SCHEMA_VERSION,)]
        assert set(NEW_SCHEMA_COLS) <= {r[1] for r in conn.execute("PRAGMA table_info(entries)")}
        assert "source" in {r[1] for r in conn.execute("PRAGMA table_info(tasks)")}
        assert conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='task_history'").fetchone()
        triggers = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}
        assert ROLLBACK_TRIGGERS <= triggers


@pytest.mark.parametrize("case_name,trigger", [
    ("after_entries_alter", "CREATE INDEX IF NOT EXISTS entries_task"),
    ("before_tasks_alter", "ALTER TABLE tasks ADD COLUMN"),
    ("before_task_history", "CREATE TABLE IF NOT EXISTS task_history"),
    ("before_triggers", "CREATE TRIGGER task_history_archived"),
    ("before_commit", "COMMIT_HOOK"),
])
def test_interrupted_first_open_rolls_back_atomically_and_recovers(tmp_path, case_name, trigger):
    if not hasattr(signal, "SIGKILL"):
        pytest.skip("SIGKILL is not available on this platform")
    db = _create_schema_15_ledger(tmp_path / f"interrupt-{case_name}.db")
    killer = f"""
import os, signal, sqlite3
orig_connect = sqlite3.connect
class KillerConn(sqlite3.Connection):
    def execute(self, sql, *args, **kwargs):
        norm = " ".join(sql.split())
        if {trigger!r} != "COMMIT_HOOK" and {trigger!r} in norm:
            os.kill(os.getpid(), signal.SIGKILL)
        return super().execute(sql, *args, **kwargs)
    def commit(self):
        if {trigger!r} == "COMMIT_HOOK":
            os.kill(os.getpid(), signal.SIGKILL)
        return super().commit()
sqlite3.connect = lambda *a, **kw: orig_connect(*a, factory=KillerConn, **kw)
from prefixwise.ledger import Ledger
Ledger({str(db)!r})
"""
    killed = subprocess.run([sys.executable, "-c", killer], capture_output=True, text=True, env=_clean_env(NEXT_SRC))
    assert killed.returncode == -signal.SIGKILL

    # The entire BEGIN IMMEDIATE migration transaction rolled back cleanly with zero corruption or row loss.
    with sqlite3.connect(db) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert conn.execute("SELECT COUNT(*) FROM entries").fetchone() == (12,)
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone() == (3,)
        assert not (set(NEW_SCHEMA_COLS) & {r[1] for r in conn.execute("PRAGMA table_info(entries)")})
        assert "source" not in {r[1] for r in conn.execute("PRAGMA table_info(tasks)")}
        assert conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='task_history'").fetchone() is None
        assert not (ROLLBACK_TRIGGERS & {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'")})

    # Next open succeeds, completes schema 18 migration, and supports all commands.
    assert _run_py_cli(NEXT_SRC, "outcomes", "--ledger", str(db), "--json").returncode == 0
    r_rep = _run_py_cli(NEXT_SRC, "report", "--ledger", str(db), "--json")
    assert r_rep.returncode == 0 and json.loads(r_rep.stdout)["summary"]["requests"] == 12
    assert _run_py_cli(NEXT_SRC, "task", "task-ok-hits", "--replace", "--success", "--source", "test",
                       "--ledger", str(db)).returncode == 0
    with sqlite3.connect(db) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert set(NEW_SCHEMA_COLS) <= {r[1] for r in conn.execute("PRAGMA table_info(entries)")}
        assert "source" in {r[1] for r in conn.execute("PRAGMA table_info(tasks)")}
        assert conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='task_history'").fetchone()
        assert ROLLBACK_TRIGGERS <= {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}


def test_half_migrated_ledger_recovers_missing_task_schema(tmp_path):
    db = _create_schema_15_ledger(tmp_path / "half.db")
    with sqlite3.connect(db) as conn:
        conn.execute("ALTER TABLE entries ADD COLUMN cache_write_12h_tokens INTEGER")
        conn.commit()
    assert _run_py_cli(NEXT_SRC, "outcomes", "--ledger", str(db), "--json").returncode == 0
    r_rep = _run_py_cli(NEXT_SRC, "report", "--ledger", str(db), "--json")
    assert r_rep.returncode == 0 and json.loads(r_rep.stdout)["summary"]["requests"] == 12
    with sqlite3.connect(db) as conn:
        assert "source" in {r[1] for r in conn.execute("PRAGMA table_info(tasks)")}
        assert conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='task_history'").fetchone()
        assert conn.execute("SELECT COUNT(*) FROM entries").fetchone() == (12,)


def test_write_lock_contention_allows_readonly_outcomes_and_post_migration_report(tmp_path):
    db_v15 = _create_schema_15_ledger(tmp_path / "lock-v15.db")
    db_v16 = _create_schema_15_ledger(tmp_path / "lock-v16.db")
    Ledger(str(db_v16)).close()  # already migrated to schema 16

    # On unmigrated schema 15 under an active BEGIN IMMEDIATE lock, read-only `outcomes` still finishes at once.
    holder15 = sqlite3.connect(db_v15, isolation_level=None)
    try:
        holder15.execute("PRAGMA journal_mode=WAL")
        holder15.execute("BEGIN IMMEDIATE")
        r = subprocess.run([sys.executable, "-m", "prefixwise", "outcomes", "--ledger", str(db_v15), "--json"],
                           capture_output=True, text=True, env=_clean_env(NEXT_SRC), timeout=5)
        assert r.returncode == 0 and json.loads(r.stdout)["requests_all"] == 12
    finally:
        holder15.execute("ROLLBACK")
        holder15.close()

    # Once migrated to schema 16, `_add_columns` skips BEGIN IMMEDIATE so even `report` finishes under a write lock.
    holder16 = sqlite3.connect(db_v16, isolation_level=None)
    try:
        holder16.execute("PRAGMA journal_mode=WAL")
        holder16.execute("BEGIN IMMEDIATE")
        r = subprocess.run([sys.executable, "-m", "prefixwise", "report", "--ledger", str(db_v16), "--json"],
                           capture_output=True, text=True, env=_clean_env(NEXT_SRC), timeout=5)
        assert r.returncode == 0 and json.loads(r.stdout)["summary"]["requests"] == 12
    finally:
        holder16.execute("ROLLBACK")
        holder16.close()


def test_running_next_serve_keeps_upgraded_ledger_accessible_and_warns_second_writer(tmp_path):
    db = _create_schema_15_ledger(tmp_path / "next-serve.db")
    proc, port = _start_serve(NEXT_SRC, db)
    try:
        _post_json(port, "/v1/chat/completions", {
            "model": "gpt-5.6-luna",
            "messages": [{"role": "system", "content": "Live next serve " + ("word " * 400)},
                         {"role": "user", "content": "ping"}],
        }, {"Authorization": "Bearer dummy", "X-Prefixwise-Session-Id": "live-next", "X-Prefixwise-Task-Id": "t-live"})
        time.sleep(0.3)
        assert (tmp_path / "next-serve.db.lock").exists()
        assert json.loads(_run_py_cli(NEXT_SRC, "report", "--ledger", str(db), "--json").stdout)["summary"]["requests"] == 13
        assert json.loads(_run_py_cli(NEXT_SRC, "outcomes", "--ledger", str(db), "--json").stdout)["requests_all"] == 13
        assert _run_py_cli(NEXT_SRC, "fixes", "--ledger", str(db), "--json").returncode == 0
        assert len(_run_py_cli(NEXT_SRC, "export", "--ledger", str(db)).stdout.splitlines()) == 13

        # A second writer process warns about the live `.lock` holder and carries on without losing rows.
        proc2, port2 = _start_serve(NEXT_SRC, db)
        try:
            _post_json(port2, "/v1/chat/completions", {
                "model": "gpt-5.6-luna",
                "messages": [{"role": "user", "content": "from second serve"}],
            }, {"Authorization": "Bearer dummy", "X-Prefixwise-Session-Id": "live-next-2", "X-Prefixwise-Task-Id": "t-live-2"})
            time.sleep(0.3)
        finally:
            _, err2 = _stop_serve(proc2)
        assert "is already writing" in err2
    finally:
        rc, _ = _stop_serve(proc)
        assert rc == 0

    with sqlite3.connect(db) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert conn.execute("SELECT COUNT(*) FROM entries").fetchone() == (14,)


# -- End-to-end cross-version tests against real v0.19.0 from git history ---------------------------------------------


def test_end_to_end_upgrade_from_real_0_19_0_to_next(tmp_path):
    src_019 = _extract_0_19_0_src(tmp_path)
    db = tmp_path / "real-019.db"

    # Populate ledger using real 0.19.0 serve --mock and 0.19.0 task CLI.
    proc, port = _start_serve(src_019, db)
    try:
        _send_synthetic_traffic(port)
        time.sleep(0.4)
    finally:
        rc, err = _stop_serve(proc)
        assert rc == 0, err
    for tid, flag in [("task-ok-hits", "--success"), ("task-fail-misses", "--failure"), ("task-ok-anthropic", "--success")]:
        assert _run_py_cli(src_019, "task", tid, flag, "--ledger", str(db)).returncode == 0

    # Save 0.19.0 outputs for report, fixes, outcomes (not present in 0.19.0), and export.
    rep_019 = json.loads(_run_py_cli(src_019, "report", "--ledger", str(db), "--json").stdout)
    fix_019_txt = _run_py_cli(src_019, "fixes", "--ledger", str(db)).stdout
    fix_019_json = json.loads(_run_py_cli(src_019, "fixes", "--ledger", str(db), "--json").stdout)
    out_019 = _run_py_cli(src_019, "outcomes", "--ledger", str(db))
    assert out_019.returncode == 2 and "invalid choice: 'outcomes'" in out_019.stderr
    exp_019 = [json.loads(l) for l in _run_py_cli(src_019, "export", "--ledger", str(db)).stdout.splitlines()]
    assert len(exp_019) == 12 and "cache_write_12h_tokens" not in exp_019[0]

    # Open the exact same ledger with next.
    out_next = json.loads(_run_py_cli(NEXT_SRC, "outcomes", "--ledger", str(db), "--json").stdout)
    rep_next = json.loads(_run_py_cli(NEXT_SRC, "report", "--ledger", str(db), "--json").stdout)
    fix_next_txt = _run_py_cli(NEXT_SRC, "fixes", "--ledger", str(db)).stdout
    fix_next_json = json.loads(_run_py_cli(NEXT_SRC, "fixes", "--ledger", str(db), "--json").stdout)
    exp_next = [json.loads(l) for l in _run_py_cli(NEXT_SRC, "export", "--ledger", str(db)).stdout.splitlines()]

    # Exact row, token, cost, cause and fixes parity.
    assert len(exp_next) == len(exp_019) == 12
    for r0, r1 in zip(exp_019, exp_next):
        for col in NEW_SCHEMA_COLS:
            assert r1[col] is None
        assert {k: v for k, v in r1.items() if k not in NEW_SCHEMA_COLS} == r0

    assert fix_next_txt == fix_019_txt
    assert fix_next_json == fix_019_json
    assert rep_next["summary"] == rep_019["summary"]
    assert rep_next["by"] == rep_019["by"]
    assert rep_next["rows"] == rep_019["rows"]
    assert rep_next["ttft"] == {}

    f0, f1 = rep_019["findings"], rep_next["findings"]
    assert set(f1) - set(f0) == {"cached_count_missing", "covers", "edit_batching", "first", "impossible_counts"}
    assert set(f0) - set(f1) == set()
    for k in f0:
        if k == "waste":
            for w0, w1 in zip(f0["waste"], f1["waste"]):
                assert {wk: wv for wk, wv in w1.items()
                        if wk not in ("example", "requests_avoidable", "requests_avoidable_priced")} == w0
        elif k == "history_edits":  # each edit gains ended_by (#429)
            assert [{ek: ev for ek, ev in e.items() if ek != "ended_by"} for e in f1[k]] == f0[k]
        else:
            assert f1[k] == f0[k], f"unexpected findings diff on {k!r}"

    # `outcomes` agrees with 0.19.0's resolved task counts and cost per successful task.
    assert out_next["tasks_resolved"] == rep_019["summary"]["tasks"]["resolved"] == 3
    assert out_next["tasks_successful"] == rep_019["summary"]["tasks"]["successful"] == 2
    assert out_next["priced_cost_usd"] == pytest.approx(rep_019["summary"]["cost"])
    assert out_next["cost_per_successful_task_usd"] == pytest.approx(rep_019["summary"]["cost_per_successful_task"])
    assert out_next["outcomes"] == [
        {"status": "success", "source": "unknown", "tasks": 2},
        {"status": "failure", "source": "unknown", "tasks": 1},
    ]


def test_upgrade_while_real_0_19_0_serve_holds_ledger_open(tmp_path):
    src_019 = _extract_0_19_0_src(tmp_path)
    db = _create_schema_15_ledger(tmp_path / "live-019.db")

    proc019, port019 = _start_serve(src_019, db)
    try:
        hdrs = {"Authorization": "Bearer dummy", "X-Prefixwise-Session-Id": "live-019", "X-Prefixwise-Task-Id": "t-live-019"}
        msg = {"model": "gpt-5.6-luna", "messages": [{"role": "system", "content": "Live " + ("pad " * 400)},
                                                     {"role": "user", "content": "before migration"}]}
        _post_json(port019, "/v1/chat/completions", msg, hdrs)
        time.sleep(0.3)
        assert (tmp_path / "live-019.db.lock").exists()

        # Pre-migration read-only `outcomes` and in-place migrating `report` while 0.19.0 serve holds the DB open.
        assert json.loads(_run_py_cli(NEXT_SRC, "outcomes", "--ledger", str(db), "--json").stdout)["requests_all"] == 13
        assert json.loads(_run_py_cli(NEXT_SRC, "report", "--ledger", str(db), "--json").stdout)["summary"]["requests"] == 13

        # The still-running 0.19.0 serve continues handling requests after schema 16 migration underneath it.
        status, _ = _post_json(port019, "/v1/chat/completions", {
            **msg, "messages": msg["messages"] + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "after migration"}],
        }, hdrs)
        assert status == 200
        time.sleep(0.3)
        health = _wait_health(port019)
        assert health["ingest"]["records"] == 2 and health["ingest"]["errors"] == 0 and health["ingest"]["unwritten"] == 0
        assert len(_run_py_cli(NEXT_SRC, "export", "--ledger", str(db)).stdout.splitlines()) == 14
    finally:
        rc, err = _stop_serve(proc019)
        assert rc == 0, err

    with sqlite3.connect(db) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert conn.execute("SELECT COUNT(*) FROM entries").fetchone() == (14,)
        assert set(NEW_SCHEMA_COLS) <= {r[1] for r in conn.execute("PRAGMA table_info(entries)")}


def test_downgrade_to_real_0_19_0_reads_and_writes_entries_cleanly(tmp_path):
    src_019 = _extract_0_19_0_src(tmp_path)
    db = tmp_path / "downgrade.db"

    # Build real 0.19.0 ledger and capture baseline 0.19.0 report/fixes.
    proc, port = _start_serve(src_019, db)
    try:
        _send_synthetic_traffic(port)
        time.sleep(0.4)
    finally:
        assert _stop_serve(proc)[0] == 0
    for tid, flag in [("task-ok-hits", "--success"), ("task-fail-misses", "--failure"), ("task-ok-anthropic", "--success")]:
        assert _run_py_cli(src_019, "task", tid, flag, "--ledger", str(db)).returncode == 0
    baseline_rep = json.loads(_run_py_cli(src_019, "report", "--ledger", str(db), "--json").stdout)
    baseline_fix = json.loads(_run_py_cli(src_019, "fixes", "--ledger", str(db), "--json").stdout)

    # Upgrade to next (migrates in place to schema 16).
    assert _run_py_cli(NEXT_SRC, "report", "--ledger", str(db), "--json").returncode == 0

    # Going back to 0.19.0 on the migrated-only ledger matches pre-upgrade 0.19.0 identically.
    assert json.loads(_run_py_cli(src_019, "report", "--ledger", str(db), "--json").stdout) == baseline_rep
    assert json.loads(_run_py_cli(src_019, "fixes", "--ledger", str(db), "--json").stdout) == baseline_fix
    back_exp = [json.loads(l) for l in _run_py_cli(src_019, "export", "--ledger", str(db)).stdout.splitlines()]
    assert len(back_exp) == 12 and set(NEW_SCHEMA_COLS) <= set(back_exp[0])

    # Now write post-upgrade schema-18 rows (cache_write_12h_tokens=30000, tag, ttft_ms, and usage_only).
    led = Ledger(str(db))
    Collector(led, PriceTable.load("")).ingest(TurnRecord.from_dict(TurnRecord(
        provider="openai", api="responses", model="gpt-6-sol",
        session_id="sess-12h", agent_id="agent-next", task_id="task-12h", request_id="req-12h",
        tag="canary-v2", ttft_ms=145, stream=True,
        blocks=fingerprint_blocks([("user", "hi")]),
        usage={"input_tokens": 300_000, "output_tokens": 1_800,
               "input_tokens_details": {"cached_tokens": 140_000, "cache_write_tokens": 50_000,
                                        "cache_write_tokens_details": {"ttl_30m_tokens": 20_000, "ttl_12h_tokens": 30_000}}},
    ).to_dict()))
    led.close()

    uo_log = tmp_path / "usage.jsonl"
    uo_log.write_text(json.dumps({
        "request_id": "req-uo", "start_time": _T0 + 50, "end_time": _T0 + 51,
        "model": "gpt-5.6-luna", "session_id": "sess-uo", "task_id": "task-uo",
        "prompt_tokens": 4000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 1000},
    }) + "\n")
    assert _run_py_cli(NEXT_SRC, "import", "gateway", "--path", str(uo_log), "--ledger", str(db), "--append").returncode == 0

    # 0.19.0 still reads all 14 rows with identical summary/rows/fixes; only unexplained_share differs for usage_only.
    rep_next = json.loads(_run_py_cli(NEXT_SRC, "report", "--ledger", str(db), "--json").stdout)
    rep_019 = json.loads(_run_py_cli(src_019, "report", "--ledger", str(db), "--json").stdout)
    assert rep_019["summary"] == rep_next["summary"]
    assert rep_019["rows"] == rep_next["rows"]
    assert rep_next["findings"]["usage_only"] == 1 and rep_next["findings"]["unexplained_share"] is None
    assert rep_019["findings"]["unexplained_share"]["requests"] == 1
    req_lines = dict(line.split(None, 1) for line in _run_py_cli(src_019, "request", "req-12h", "--ledger", str(db)).stdout.splitlines() if line.strip())
    assert req_lines["cache_write_12h_tokens"] == "30000"
    assert req_lines["tag"] == "canary-v2"
    assert req_lines["ttft_ms"] == "145"

    # 0.19.0 serve --mock writes new schema-15 rows cleanly to the upgraded ledger, and 0.20.0 reads them back.
    proc2, port2 = _start_serve(src_019, db)
    try:
        status, _ = _post_json(port2, "/v1/chat/completions", {
            "model": "gpt-5.6-luna", "messages": [{"role": "user", "content": "post-downgrade 0.19.0 turn"}],
        }, {"Authorization": "Bearer dummy", "X-Prefixwise-Session-Id": "sess-back-019", "X-Prefixwise-Task-Id": "t-back"})
        assert status == 200
        time.sleep(0.3)
    finally:
        assert _stop_serve(proc2)[0] == 0

    assert json.loads(_run_py_cli(NEXT_SRC, "report", "--ledger", str(db), "--json").stdout)["summary"]["requests"] == 15
    with sqlite3.connect(db) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        row = conn.execute(
            "SELECT schema_version, cache_write_12h_tokens, tag, ttft_ms FROM entries WHERE session_id='sess-back-019'"
        ).fetchone()
        assert row == (15, None, None, None)


def test_downgrade_0_19_0_task_overwrite_must_not_misattribute_source(tmp_path):
    src_019 = _extract_0_19_0_src(tmp_path)
    db = _create_schema_15_ledger(tmp_path / "downgrade-source.db")

    # Upgrade to next and set a sourced outcome (`success`, source=`test`).
    assert _run_py_cli(NEXT_SRC, "task", "task-ok-hits", "--replace", "--success", "--source", "test",
                       "--ledger", str(db)).returncode == 0
    # Downgraded 0.19.0 records an unsourced failure for the same task.
    assert _run_py_cli(src_019, "task", "task-ok-hits", "--failure", "--ledger", str(db)).returncode == 0

    # The 0.19.0 failure counts, but not as the test's: that result moved to the history.
    assert metrics.outcomes(str(db))["outcomes"] == [
        {"status": "success", "source": "unknown", "tasks": 1},
        {"status": "failure", "source": "unknown", "tasks": 2},
    ]
    led = Ledger(str(db))
    try:
        assert [(h["success"], h["source"]) for h in led.task_outcome_history("task-ok-hits")] == [
            (True, None), (True, "test")]
    finally:
        led.close()


def test_downgrade_0_19_0_prune_must_not_leak_task_history_to_another_owner(tmp_path):
    src_019 = _extract_0_19_0_src(tmp_path)
    db = _create_schema_15_ledger(tmp_path / "downgrade-prune.db")

    # Upgrade to next and create a task_history entry via --replace for owner (acme, platform).
    assert _run_py_cli(NEXT_SRC, "task", "task-fail-misses", "--replace", "--failure", "--source", "ticket",
                       "--ledger", str(db)).returncode == 0
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE entries SET recorded_at = 1000 WHERE task_id = 'task-fail-misses'")
        conn.commit()

    # Downgraded 0.19.0 prunes the expired entries.
    assert _run_py_cli(src_019, "prune", "--older-than", "365d", "--ledger", str(db)).returncode == 0

    # Another owner later reuses the same task_id under next; it must not inherit the pruned owner's history.
    led = Ledger(str(db))
    try:
        led.record(LedgerEntry(
            session_id="other-s", agent_id="a", provider="openai", model="gpt-5.6-luna",
            cause="none", prompt_tokens=100, cached_tokens=0, avoidable_tokens=0, avoidable_cost=0,
            task_id="task-fail-misses", org="other-org", team="other-team",
        ))
        led.flush()
        assert led.task_outcome_history("task-fail-misses") == []
    finally:
        led.close()


def test_old_writer_after_reopen_in_same_clock_tick(tmp_path, monkeypatch):
    src_019 = _extract_0_19_0_src(tmp_path)
    db = _create_schema_15_ledger(tmp_path / "same-tick.db")
    task = "task-ok-hits"
    led = Ledger(str(db))
    with monkeypatch.context() as m:
        m.setattr(time, "time", lambda: 123.)
        led.set_task_outcome(task, True, source="test")
        led.set_task_outcome(task, None, replace=True)
        led.set_task_outcome(task, True, source="test")
    led.close()
    assert _run_py_cli(src_019, "task", task, "--failure", "--ledger", str(db)).returncode == 0
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT success, source FROM tasks WHERE task_id = ?", (task,)).fetchone() == (0, None)
        assert conn.execute("SELECT success, source, recorded_at FROM task_history WHERE task_id = ? ORDER BY id",
                            (task,)).fetchall() == [(1, "test", 123.)] * 2
    conn.close()
