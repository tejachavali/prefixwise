# Read GPU samples alongside a registered export

Use `--gpu-csv` on `observe` or `diagnose` to answer questions like “How often did
this device report 100% utilization?” or “How close did reported memory use get to
the reported total?” This is **device context**, not a measurement of the app. The
CSV can cover a different interval or include work from other processes. Prefixwise
does not match samples to requests, attribute a bottleneck or change the cache verdict.

## Collect one capture

On one host with NVIDIA's `nvidia-smi`, run this separately during the window you
want to study. Stop it with Ctrl-C and check that the final line is complete. The
one-second poll interval is an example, not an assumption in the report.

```sh
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv -l 1 > gpu.csv
```

Keep the header and units. The supported layout looks like this (illustrative rows):

```csv
timestamp, index, utilization.gpu [%], memory.used [MiB], memory.total [MiB]
2026/04/01 12:00:00.000, 0, 20 %, 500 MiB, 800 MiB
2026/04/01 12:00:01.000, 0, 100 %, 790 MiB, 800 MiB
```

Keep the file **outside** the registry. Substitute your registry and registered name:

```sh
prefixwise observe --registry ./registry --app demo --gpu-csv gpu.csv --verbose
prefixwise diagnose --registry ./registry --app demo --gpu-csv gpu.csv --json
```

Prefixwise reads the file locally only when requested. It doesn't run `nvidia-smi`
or need a GPU. Use one finished, regular UTF-8 file without links (at most 8 MiB
and 20,000 nonblank data rows, including duplicates). A file or header error stops
the command. Don't concatenate hosts, restarts or captures with changing device
indices or clock shifts; the CSV doesn't identify them reliably.

## Read the result

`accelerator.devices` lists anonymous series in order of first appearance, one per
index. No index, raw timestamp or path is reported. For each series:

- `samples` counts distinct sample timestamps, `start_offset_ms` is relative to the
  first timestamp anywhere in this CSV, `span_ms` runs from first to last sample,
  and `max_gap_ms` is the largest interval between adjacent timestamps (unknown for
  a single sample). These describe the file, not continuous coverage or app runtime.
- `utilization_pct` and `memory_used_mib` each give their own sample count, median
  and peak. Samples have equal weight regardless of spacing. `at_100` counts
  readings of exactly 100%, not time at full throughput.
- `paired_samples` counts rows with **both** used and total memory. Only these
  contribute to `min_headroom_mib` (minimum total minus used) and `at_capacity`
  (count of equal readings). The example has 10 MiB minimum headroom and zero
  equal readings. This difference isn't guaranteed allocatable memory, and even
  equality doesn't establish an allocation failure.

`observed` means all supplied rows had all metrics, not that every device or
interval was sampled. `partial` means a metric was missing (`N/A`, `[N/A]` or
`[Not Supported]`); `unavailable` means no utilization or used-memory readings.
Missing values are not zero. Identical readings at the same index and timestamp
count once. A conflict there, changing total for an index, invalid timestamp,
malformed row, wrong units or impossible reading makes the capture `ambiguous`:
only row counts are reported, with no device measurements.
