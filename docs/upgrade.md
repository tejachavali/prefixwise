# Upgrading Prefixwise from 0.19.0 to 0.20.0

This note documents upgrading an existing Prefixwise **0.19.0** installation and SQLite ledger
(schema 15) to **0.20.0** (schema 18), including live-proxy behavior, interrupted first open,
fresh installs, and rolling back to 0.19.0.

## Before you upgrade

1. **Back up the ledger before migrating.** Stop `prefixwise serve` / `prefixwise collect`, checkpoint
   WAL so the main `.db` file is self-contained, and copy it:

   ```sh
   sqlite3 prefixwise.db "PRAGMA wal_checkpoint(TRUNCATE);"
   cp prefixwise.db prefixwise.db.0.19.0.bak
   ```

2. **Upgrade collectors before sending `X-Prefixwise-Tag`.** A collector running 0.16.0–0.19.0 ignores
   `tag:<label>` on judged turns but rejects failed or shed turns carrying it. Without the header,
   existing edges and collectors interoperate unchanged.

3. **Install 0.20.0 and verify the build:**

   ```sh
   pip install --upgrade prefixwise==0.20.0
   python -c 'import prefixwise, prefixwise.ledger as l; print(prefixwise.__version__, "schema", l.SCHEMA_VERSION)'
   ```

   Expected output: `0.20.0 schema 18`.

4. **Review changelog items affecting new traffic and external sinks** (`CHANGELOG.md` under
   `## 0.20.0 -> Before you upgrade (from 0.19.0)`):
   - **ClickHouse sinks:** add `cache_write_12h_tokens Nullable(Int64)`, `tag Nullable(String)`, and
     `ttft_ms Nullable(Int64)` before rows populating them arrive (`docs/DATA.md` has the exact
     `ALTER TABLE`). JSONL and ClickHouse sinks omit these keys when empty.
   - **Chat Completions `functions`:** each function now becomes a tool block (`function_call` is
     compared as a prompt parameter). In a session spanning the upgrade, the first call after upgrade
     compares against a turn recorded without function blocks and can read as one `tool_catalog_change`.
   - **Bedrock Claude via LiteLLM `completion()`:** now judged from the Converse body sent to Bedrock
     and reads `outputConfig` as `output_config`.
   - **Bedrock India profiles (`in.`):** now priced at 1.1x the global endpoint (regional rate); older
     ledger rows keep their recorded cost.
   - **`import gateway` and copy intake (`POST /api/v1/copies`):** new rows record `stream` (old rows
     keep `stream = 0`), usage-only stream responses with output tokens are now judged, and gateway
     usage logs without request bodies are imported as `detail = 'usage_only'` (`#436`). Re-importing
     mixed logs produces more rows than 0.19.0.

## What changes in the SQLite ledger (schema 15 -> 18)

Opening a 0.19.0 ledger for writing (`report`, `fixes`, `export`, `task`, `serve`, `collect`,
`import`, `prune`, `request`) migrates it in place inside one `BEGIN IMMEDIATE` transaction:

- `entries` gains three nullable columns:
  - `cache_write_12h_tokens INTEGER` (schema 16)
  - `tag TEXT` (schema 17, `X-Prefixwise-Tag`)
  - `ttft_ms INTEGER` (schema 18, time to first bytes on streamed answers)
  Existing rows are **not** rewritten: they keep `schema_version = 15` and `NULL` in all three new columns.
- `tasks` gains one nullable column: `source TEXT`. Existing task labels keep `source IS NULL`
  (reported as `unknown` by `outcomes` and `inspect`).
- A new table `task_history` is created to archive replaced task labels from `prefixwise task --replace`.
- Two indexes support correction and retention lookups: `task_history_task` on the history
  and `entries_task_owner` on task ID and owner for requests with a task ID. Building the latter
  on an existing ledger takes a write lock and extra disk space; allow time for this on large files.
- Three persistent triggers protect the outcome metadata: `task_history_archived` detaches a
  source when a correction archives the current label (the correcting writer supplies the new
  source); `tasks_unarchived_change` handles an old writer that changes a label without archiving it;
  `entries_owner_gone` clears history and attribution when the last request of an owner is deleted.
  The distinction depends on the archive operation, not on the clock producing unique timestamps.

Read-only commands behave as follows before migration:

- `prefixwise outcomes --ledger FILE` opens the database read-only (`mode=ro`) without migrating it.
  The `.db` file stays byte-for-byte unchanged, and pre-upgrade task rows are reported with
  `source: "unknown"`.
- `prefixwise export --ledger FILE --register SLUG --registry DIR` also opens read-only and refuses an
  unmigrated schema-15 ledger with exit code 2 (`prefixwise: registration requires a current Prefixwise ledger`).
  Open the ledger once with any normal command (`report`, `fixes`, `export`, `serve`, `task`) to
  migrate it to schema 18, after which `--register` succeeds.

## Output differences on an upgraded 0.19.0 ledger

No rows are lost. Stored token counts, costs, avoidable tokens/costs, causes, `fixes` output, and
resolved task metrics match 0.19.0 identically. Each visible difference is intentional and covered
by `CHANGELOG.md`:

| Command | Parity on migrated 0.19.0 rows | Differences vs 0.19.0 (`CHANGELOG.md`) |
|---|---|---|
| `prefixwise report` (text) | Totals, bill split, avoidable totals, expected misses, and task costs match identically. | Prepends `What to change first` and `Compare after fix`; ranks avoidable causes by dollar cost when every avoidable request is priced (`ranked_by: "cost"`), rather than by tokens then name (`What to change first, and compare after fix`). For `routing_miss` / `evicted`, wording is shorter and splits confirmed/inferred/unmarked evidence (`Evidence in the report`, `#439`). |
| `prefixwise report --json` | `summary`, `by`, `rows`, and all 23 existing `findings` keys match identically. | Adds top-level `"ttft"` (`{}` when no rows have `ttft_ms`, `#395`), top-level `findings` keys `first`, `covers`, `cached_count_missing`, `impossible_counts` (and `usage_only` when usage-only rows exist), plus per-waste-cause `example`, `requests_avoidable`, and `requests_avoidable_priced`. |
| `prefixwise report --before old.json` | Accepts a saved 0.19.0 `report --json` file (exit 0). | Notes `times not recorded` and withholds the "before" avoidable-cost cell because 0.19.0 JSON did not record `requests_avoidable_priced`. |
| `prefixwise fixes` (text & `--json`) | Identical in both text and JSON. | None on migrated rows. |
| `prefixwise outcomes` | Matches 0.19.0 `report`'s resolved task counts, total cost, and `cost_per_successful_task` when coverage is complete. | New subcommand in 0.20.0 (`0.19.0` exits 2 with `invalid choice: 'outcomes'`); reads schema 15 without migrating (`Task outcome coverage`, `#459`). |
| `prefixwise export` (JSONL & CSV) | Same row count; all 64 schema-15 columns match identically. | Adds `cache_write_12h_tokens`, `tag`, and `ttft_ms` (`null` in JSONL, empty in CSV) for migrated rows (`Ledger schema 15 -> 18`, `#295`, `#394`, `#395`). `--with-outcomes -o FILE` adds `task_source` (`null` for pre-upgrade tasks) and current `task_success` without mutating `entries`. |

## Upgrading with a running `serve` and interrupted first open

- **Ledger left open by a running 0.19.0 `serve`:** Under WAL mode, 0.20.0 can run read-only
  `outcomes` immediately and can migrate the ledger in place (`15 -> 18`) on `report` / `fixes` /
  `export` while `0.19.0 serve` stays open. The still-running `0.19.0 serve` continues writing
  schema-15 rows cleanly (leaving `cache_write_12h_tokens`, `tag`, and `ttft_ms` NULL). Still, move
  every writer to one version soon, because 0.19.0 doesn't check outcome sources (see below), and do
  not run two `serve` processes on one ledger file (`0.20.0` warns via `<ledger>.lock` because two
  proxies split conversation state and compete for the write lock).
- **Write-lock contention:** While another process holds an active SQLite write transaction
  (`BEGIN IMMEDIATE`), read-only `outcomes` still completes immediately. The first migrating open
  waits up to 10 seconds for the write lock; if the lock does not clear, it exits 1
  (`database is locked`) without altering or corrupting the schema-15 file. Once the schema and
  triggers are current, checking them on open does not require taking the write lock.
- **Interrupted first open:** Because `Ledger.__init__` starts one `BEGIN IMMEDIATE` transaction
  before `ALTER TABLE entries` and holds it through `ALTER TABLE tasks ADD COLUMN source`,
  `CREATE TABLE IF NOT EXISTS task_history`, and all three triggers, a crash or `SIGKILL` at any
  point before `commit()` rolls back every schema change atomically. The ledger stays intact at
  schema 15 (`PRAGMA integrity_check = ok`, zero rows lost) and migrates cleanly on the next open.
  A ledger left partially migrated externally (for example, `entries` migrated without `tasks.source`,
  `task_history`, or triggers) also recovers cleanly on the next open.

## Rolling back to 0.19.0

Reinstall the published PyPI 0.19.0 wheel with its pinned hash:

```sh
cat <<'EOF' > req-0.19.0.txt
prefixwise==0.19.0 \
    --hash=sha256:1708511681c205b39037bcc8601f4434560aadeebef649066d717c49d704d988
EOF
pip install --no-deps --force-reinstall --require-hashes --only-binary=:all: -r req-0.19.0.txt
```

### What works on an upgraded ledger under 0.19.0

- **Migrated-only ledger (no new 0.20.0 features used):** `0.19.0 report`, `fixes`, `export`, and
  `request` succeed with zero lost rows; `report --json` and `fixes --json` match pre-upgrade 0.19.0
  identically. `0.19.0 export` includes the three added columns (`cache_write_12h_tokens`, `tag`,
  `ttft_ms`) because it runs `SELECT * FROM entries`.
- **Reading schema-18 rows and writing new request rows:** `0.19.0` reads schema-18 rows (including
  rows with `cache_write_12h_tokens`, `tag`, and `ttft_ms` populated) without error, and `0.19.0 serve`
  continues appending schema-15 rows (leaving the new columns NULL), which `0.20.0` reads cleanly afterward.

### Writing task outcomes or pruning with 0.19.0

0.19.0 knows neither `tasks.source` nor `task_history`. The triggers are stored in the ledger
file, so they also run when 0.19.0 writes to it:

- **`0.19.0 task` on a result that has a source.** 0.19.0 doesn't ask for `--replace`, so its new
  result is accepted. If that result differs, the new one has source `unknown`. The old one moves to
  `task_history` with its source, if the task still has requests in the ledger. A failure recorded by
  0.19.0 that replaces a test success therefore shows as `failure (unknown)`.
- **`0.19.0 prune`.** When an owner's last request for a task ID is deleted, that ID's history and
  source go too. A different `(org, team, project)` that reuses the ID later doesn't see them.

**Earlier builds of `next`:** A schema-16/17/18 ledger from a preview build may still have missing
or older triggers. Stop writers, open the ledger for writing once with 0.20.0 (for example,
`prefixwise report`), and wait for it to succeed before restarting old writers. Missing or outdated
guards are installed in a single write transaction. If installation is interrupted, the previous set
remains; repeat the upgrade before resuming writes. This cannot repair history or sources left by
earlier writes.

Rolling back the software alone does not remove these indexes or triggers. They continue to run for old
writers. Restoring a pre-upgrade backup instead restores its original schema and contents.

### What 0.19.0 still reads differently

`usage_only` rows imported by 0.20.0 (`#436`) read as unexplained misses in 0.19.0. Total rows, token
counts, and costs match, but 0.19.0 does not exclude `detail = 'usage_only'` from
`findings.unexplained_share`.

### Going back to the backup instead

Restoring `prefixwise.db.0.19.0.bak` returns the exact ledger from before the upgrade and drops
everything recorded since. Stop every Prefixwise process first, and delete `prefixwise.db-wal` and
`prefixwise.db-shm` if they are still there: they belong to the file you are replacing.

## Automated tests

Run the upgrade suite offline from the repository root:

```sh
PYTHONPATH=src pytest tests/test_upgrade_from_0_19.py
```

All schema-15 migration, parity, fresh-install, live-serve, write-lock, and `SIGKILL`-interrupted
open tests run offline without network access. Cross-version tests against the real `v0.19.0`
codebase extract `src/prefixwise` from the `v0.19.0` git tag. They are skipped in a checkout without
that tag, such as a shallow clone; run `git fetch origin tag v0.19.0` first to include them.
