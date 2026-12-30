# Follow one slow request into the engine

Use `prefixwise.request_timeline.request_timeline` locally when you have a [Prefixwise OTLP export](opentelemetry.md) and an engine record carrying **the same Prefixwise request ID**. A trace ID, provider response ID, session, model, batch or nearby timestamp is not a substitute. The proxy does not automatically put its request ID on engine telemetry. If your instrumentation cannot establish that mapping for a single attempt, don't construct the record.

## Try a synthetic request

```python
import json
from prefixwise.request_timeline import request_timeline

spans = b'''{"resourceSpans": [{
  "resource": {"attributes": [{"key":"tenant.id","value":{"stringValue":"demo"}}]},
  "scopeSpans": [{"scope":{"name":"prefixwise"}, "spans":[{
    "traceId":"11111111111111111111111111111111", "spanId":"2222222222222222",
    "name":"chat example", "kind":3,
    "startTimeUnixNano":"1775044800000000000", "endTimeUnixNano":"1775044800900000000",
    "attributes":[{"key":"prefixwise.request_id","value":{"stringValue":"slow-1"}},
                  {"key":"gen_ai.operation.name","value":{"stringValue":"chat"}}]
  }]}]
}]}'''
engine = b'''{"tenant.id":"demo", "prefixwise.request_id":"slow-1", "clock":"shared_unix_ns",
  "queued_ns":"1775044800020000000", "scheduled_ns":"1775044800650000000",
  "first_token_ns":"1775044800680000000", "finished_ns":"1775044800800000000"}'''
gpu = b'''timestamp, index, utilization.gpu [%], memory.used [MiB], memory.total [MiB]
2026/04/01 12:00:00.010, 0, 40 %, 500 MiB, 800 MiB
2026/04/01 12:00:00.850, 0, 90 %, 600 MiB, 800 MiB'''

report = request_timeline(spans, engine, tenant_id="demo", request_id="slow-1",
                          gpu_csv=gpu, gpu_tenant_id="demo", gpu_clock="shared_utc")
print(json.dumps(report, indent=2))
```

The 900 ms request entered the queue at +20 ms, was first scheduled at +650 ms, produced its first token at +680 ms and finished engine work at +800 ms. That's 630 ms from queue entry to scheduling. The report does not explain why. The two device snapshots at +10 and +850 ms are **time-matched shared context**: both fall inside the request, even though neither falls inside the engine interval. They could include other requests and processes. They show neither continuous coverage nor which operations used the GPU, exclusive occupancy or a cause of latency.

## Inputs and trust boundary

Supply finished UTF-8 snapshots as `bytes` (up to 8 MiB and 20,000 spans, engine rows or GPU samples per input). Use one trusted deployment and tenant. IDs are case-sensitive strings of 1–256 ASCII letters, digits, dots, underscores, colons or hyphens starting with a letter or digit. Never use placeholders, shortened IDs or labels derived from time. The reader checks consistency, not provenance or clock synchronization.

- `spans`: one OTLP JSON object or one per line. Set `tenant.id` on the resource or every span, e.g. via `OTEL_RESOURCE_ATTRIBUTES=tenant.id=demo` when exporting. No other organization labels recognized by `inspect` may be present. The selected span must come from instrumentation scope `prefixwise`, with `prefixwise.request_id` on the span itself. Supported forms are client model calls (`gen_ai.operation.name`: `chat`, `generate_content`, `text_completion`) and internal `prefixwise.cache` spans with `prefixwise.provider`. Supply valid OTLP hex trace/span IDs and a positive-duration Unix nanosecond window. Mixed scopes, dropped attributes and repeated identities withhold the timeline. Missing parents alone are fine: this API doesn't walk parent links.
- `engine`: one JSON object or one per line, exactly the fields above. Each ID must appear only once. Report initial queue entry, initial scheduling, first actual output token and engine completion, in order within the request. `shared_unix_ns` attests that these timestamps use the same synchronized Unix clock as the export. Use positive integers or canonical decimal strings below 2⁶⁴. Don't convert durations, monotonic ticks or unsynchronized clocks by guessing an origin.
- `gpu_csv` (optional): one [native GPU CSV capture](accelerator.md). Only set `gpu_tenant_id` and `gpu_clock="shared_utc"` when the capture is from the intended scope and the timestamps are known to be synchronized UTC throughout. The CSV itself has no zone. No local timezone, offset or clock correction is inferred. Omit the capture if uncertain. This API doesn't change the separate `observe` and `diagnose` device summaries.

## JSON result (version 1)

`request_duration_ns` measures the selected span. `engine_offsets_ns` gives `queued`, `scheduled`, `first_token` and `finished` relative to the span start. `gpu_context` has `relation: "time_matched_shared_context"` and anonymous `devices` with the [device sample statistics](accelerator.md) for timestamps in `[request start, request end)` only. `first_offset_ns` and `last_offset_ns` replace `start_offset_ms`, relative to the request start. No interpolation, per-operation attribution or time weighting. Concurrent requests can show the same samples.

Unavailable observations are `null`, not zero. `unknowns.request` explains why no window was selected; without one neither other source is matched. Otherwise `unknowns.engine` and `unknowns.gpu` report missing or unusable evidence independently. For example, duplicate engine rows withhold engine offsets, and an unverified GPU clock withholds device context. Results contain no raw IDs, timestamps or supplied text.
