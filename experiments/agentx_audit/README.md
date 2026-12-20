# Inspect AgentX latency and request counts offline

Use saved AIPerf exports to find the time users waited for a first token and a complete request. Check whether the same requests are in the Prefixwise ledger. There is no network access, serving change, replay, model dependency or GPU requirement. Use Python 3.10+.

## First pass

From the repository root, point the program at a saved run directory, individual archives, or a directory containing several runs. A directory is scanned recursively. Use a dedicated directory of trusted run data. Large compressed tarballs must be read sequentially, including the unrelated bytes the reader skips.

```bash
python3 -B experiments/agentx_audit/audit.py ./saved-runs > audit.json
```

The program writes aggregate JSON to stdout. Add `--local-index` to print the mapping of aliases to local paths on stderr. Keep the mapping private. Aliases are sequential within one invocation. Make a local note of which run, engine, commit and configuration each alias identifies.

| Input under the same folder inside one archive or directory | What the reader uses |
|---|---|
| `profile_export_aiperf.json` | Labelled latency statistics, counts, cancellation and submission flags where available. Preferred summary. |
| `profile_export_aiperf.csv` | Fallback metrics and a cross-check of common fields. Requires named metric, statistic and unit headers or a latency unit in the metric name. |
| `profile_export.jsonl` | Per-request statistics. Only successful records explicitly labelled `profiling` contribute to the latency distributions. |

Pass the directory to combine loose files. A single named file selects just that file. Supported outer containers are ZIP, tar, tar.gz, tgz, tar.bz2 and tar.xz. The program reads regular members without unpacking archives, skips raw response and input files, and groups each inner directory independently. It does not traverse nested archives. Run phases and repeated trials may produce multiple groups. Never sum them together. Per-file limits are 8 MiB per summary, 96 MiB per records file and 256 MiB of selected bytes per invocation. Separate large batches.

## Interpret one result

- `metrics_ms.time_to_first_token` measures first response time. `metrics_ms.request_latency` measures full request latency. These are per request. A task may involve many requests. Look for p50, p95, p99 and observation count. Missing values remain absent or null.
- `from_profiling_records_ms` is a separate calculation from individual successful requests, with linear interpolation at (n − 1) × percentile. Printed and recomputed values can differ by rounding or percentile convention. The tool checks the means and count coverage. It never averages percentiles across runs.
- `profile_success_count` comes from the summary's request_count.avg or the successful profiling records. `profile_error_count` stays unknown when no error count or records exist. Some clean runs omit error-only metrics. Review skipped requests, cancellations, invalid submissions and missing phases before comparing trials.
- Exit 0 means no configured check raised a flag. Exit 1 means review the JSON for warnings. Exit 2 means no usable latency measurement or incompatible inputs. For malformed files check paths and schema locally. A missing unit, absent p95 or incomplete table is never inferred from column order.
- JSON uses fixed keys and anonymous run aliases. It excludes input configuration, headers, prompt text, record IDs, arbitrary cause strings and paths. Review locally before sharing. `--local-index` is a separate and deliberately private stream.

## Compare against the ledger

Select one profile group and export the Prefixwise ledger for that run. The proxy generates its own request ID. For each request, pair the AIPerf `metadata.x_request_id` with the `X-Prefixwise-Request-Id` returned in that response. Store the pairs privately in a UTF-8 CSV with this header and one row per request, including warmup.

```csv
x_request_id,request_id
client-1,local-1
client-2,local-2
```

```bash
prefixwise export --ledger ./one.db -o ./rows.jsonl
python3 -B experiments/agentx_audit/audit.py ./one-run --ledger ./rows.jsonl --id-map ./pairs.csv > matched.json
```

Both columns must contain unique, nonblank IDs. With a map, only listed pairs can match. A missing match for any successful profile request suppresses the cache and latency breakdown. Omit `--id-map` only if the two sources already use the same IDs. When historical runs lack pairs, compare counts and overall latency only. Never infer pairs from row order, timestamps, sessions or token counts.

Every ledger row needs a unique string `request_id` and integer HTTP `status`. Optional fields are `error`, `cause`, `prompt_tokens` and `cached_tokens`. The example below uses synthetic data.

```json
{"request_id":"local-1","status":200,"error":null,"cause":"evicted","prompt_tokens":4096,"cached_tokens":0}
```

1. Check `ledger_success_minus_profile_success`. Prefixwise successes exclude non-2xx and stream errors. Inspect ledger failures separately.
2. Check `matched_profile_success`, `matched_explicit_warmup`, `unmatched_profile_success` and `ledger_success_unexplained`. Only common IDs labelled warmup count as explained warmup. The harness can omit warmup from the export. A repeated count offset alone cannot establish its cause.
3. If every successful profile request has an exact ID match and coverage checks pass, inspect `observed_latency_ms_by_cause`. It groups the supplied labels evicted, none and other. The label none can include restores. The tool does not reclassify evidence. `profiling_cached_pct` uses sums of cached and prompt tokens for the matched successes only, provided all report usage.
4. A latency difference between those groups is descriptive. Prompt sizes, queue depth, turn index, output length and competing sessions can differ. Do not interpret it as the time a fix would save.

## Optional board energy

Use a separate CSV from the same isolated board and a synchronized clock. Provide one timestamped power sample per row, in increasing order. Headers must include `timestamp` and one of `power.draw [W]`, `power_w` or `watts`. If present, device index and UUID must stay constant. Use offset-aware timestamps or pass `--gpu-utc` only after verifying that unzoned samples are UTC.

```bash
python3 -B experiments/agentx_audit/audit.py ./one-run --gpu ./board.csv --gpu-utc > power.json
```

The reader needs epoch nanoseconds in individual profiling records. It integrates linearly interpolated board watts from the first successful profiling request start to the last end, including intervening waits. This observed window can differ from the scheduled benchmark interval. It rejects missing boundaries, intervals over two seconds inside the window, time reversals, detected mixed devices, profile errors and invalid submissions. No subtraction of idle power. No claim about wall power, host RAM, money, energy saved or tasks completed. Compare host offload with a full-node meter before making a system energy claim.

## Before any new comparison

Freeze model, engine, versions, input set, seed, concurrency, duration, context limit, cache settings, warmup and hardware. Record the actual selected cohort, cancellations, token sizes, completions and throughput for each run. Repeating the same settings estimates scheduling variation. Then alternate control and candidate order and change only the cache setting under test. A time-limited run can serve a different number of requests even with a fixed seed. Compare throughput and tails together. Use a separately graded workload for correctness or cost per successful task.

## Checks and schema references

```bash
python3 -B -m unittest discover -s tests -p test_agentx_audit.py
```

This offline experiment uses documented layouts and synthetic tests. Export fields vary by build. Confirm the exact output format against the installed harness before interpreting an audit.

- [AgentX metrics, validity and run design](https://github.com/SemiAnalysisAI/agentx-harness/blob/master/docs/benchmark-modes/semianalysis-agentx-faq.md)
- [AIPerf summary schema in AgentX](https://github.com/SemiAnalysisAI/agentx-harness/blob/master/docs/reference/json-export-schema.md)
- [Per-request fields in AgentX](https://github.com/SemiAnalysisAI/agentx-harness/blob/master/docs/tutorials/working-with-profile-exports.md)
- [Prefixwise ledger fields](https://github.com/tejachavali/prefixwise/blob/main/docs/DATA.md)
