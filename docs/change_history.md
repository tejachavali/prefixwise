# What changed before a regression? (local Python API, v1)

Use `prefixwise.change_history.changes_before` when you already know when a
regression was observed and have a complete configuration history for the
same workload. It reads one local JSON file, not the ledger or a provider.
It neither detects the regression nor establishes its cause.

## Example

This synthetic export has a prompt version change 30 seconds before the observation.
The repeated characters stand in for private tags. In production get the query tags
and observation times independently of the history, not from its first row.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from prefixwise.change_history import changes_before

start = 1_800_000_000_000_000_000
end = start + 60_000_000_000
baseline = dict(sequence=0, at_ns=start, event_id="1" * 64,
                tenant="a" * 64, scope="b" * 64, deploy="c" * 64,
                prompt_version="d" * 64, model="e" * 64, settings="f" * 64)
update = dict(baseline, sequence=1, at_ns=end - 30_000_000_000,
              event_id="2" * 64, prompt_version="3" * 64)
export = dict(version=1, complete_through_ns=end, last_sequence=1,
              snapshots=[baseline, update])
with TemporaryDirectory() as folder:
    path = Path(folder) / "history.json"
    path.write_text(json.dumps(export), encoding="utf-8")
    report = changes_before(path, tenant="a" * 64, scope="b" * 64,
                            baseline_ns=start, regression_ns=end)
print(json.dumps(report, indent=2))
```

```json
{
  "version": 1, "status": "observed", "evidence": "temporal_association_only",
  "changes": [
    {"field": "prompt_version", "before_regression_ns": 30000000000,
     "from_version": 1, "to_version": 2}
  ],
  "net_changed": ["prompt_version"], "reverted": []
}
```

Version numbers start at 1 **per field, per report**, in order of first
appearance. They cannot identify a release in another report. `changes` records
every transition in time order; a new event carrying the same state contributes
none. `net_changed` names the fields still different from baseline at observation.
`reverted` names fields that changed but ended back at baseline (for example,
1 → 2 → 1). Fields in neither list never changed in the supplied window.

## Input contract

Use a trusted directory and one finished regular UTF-8 JSON file, at most 1 MiB
and 1,024 snapshots including the baseline. The shared local reader checks up to
8 MiB plus one byte before the 1 MiB validation limit. No final symlink or hard
links; platforms without no-follow opens return `unknown`. Use exactly the keys
above, with no duplicates, optional fields or nulls.

- All times are integer **Unix nanoseconds** in `[0, 2^63)`, on the same clock.
  `baseline_ns` is the known-good instant, strictly earlier than `regression_ns`.
  Preserve integer precision; do not round-trip through floating point.
- `version` is the integer `1`. `complete_through_ns` attests the source captured
  **all** effective updates through and including `regression_ns` and must equal it.
  `last_sequence` is the source's final sequence number for this window, not a
  count recomputed from a potentially truncated export.
- `snapshots` starts with the full state effective at `baseline_ns` (sequence 0).
  Supply the full state after each subsequent event, in strictly increasing
  `at_ns` order, with consecutive integer `sequence` values through `last_sequence`.
  Only include a baseline alone when the source attests no subsequent events.
  A single atomic update can change several fields. Separate rows sharing an
  instant, or any row at or after the observation, invalidate the entire report.
  Never drop a tied event to make the window fit.
- Every row has `tenant` and `scope` matching the caller's expected tenant and
  stable workload boundary (for example, application, environment and cohort),
  a unique `event_id`, and the effective `deploy`, `prompt_version`, `model`
  (including revision) and `settings` (including resolved defaults).
  These seven values must each be nonzero, 64-character lowercase hexadecimal
  tags. Use stable, domain-separated keyed tags within the export, as in the
  [repeated input example](repeated.md). Never supply text, labels or secrets.
  Protect the export: tags reveal equality. Only relative times and local
  version numbers accompany the fixed field names in the output.

A rejected history returns just `{"version":1,"status":"unknown","reason":"invalid_timing"}`
(or `invalid_query`, `unreadable`, `too_large`, `invalid_history`, `incomplete_history`,
`scope_mismatch`), never a partial finding or a measured zero. The reader checks
format and consistency, not source honesty, tag derivation, clock accuracy or
which version actually served a particular request. If the source cannot attest
coverage or the workload had multiple simultaneous configurations, do not use
this comparison.
