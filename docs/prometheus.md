# Prometheus and Grafana

`prefixwise serve` exposes `GET /metrics` in the Prometheus text format: every request it
records, by provider, model and miss cause. Point Prometheus at it, import the dashboard, load
the alert rules, and the cache's health sits next to the rest of your services.

## Scrape it

```yaml
# prometheus.yml
scrape_configs:
  - job_name: prefixwise
    static_configs:
      - targets: ["127.0.0.1:8080"]      # where prefixwise serve listens
    # With keys or PREFIXWISE_AUTH_TOKEN set, /metrics needs one too (a key with the read scope:
    # prefixwise keys new --name prometheus --scope read):
    # authorization:
    #   credentials: <your key>          # sent as Authorization: Bearer
rule_files:
  - prefixwise-rules.yml                 # deploy/prometheus/prefixwise-rules.yml
```

Several Prefixwise processes (one per replica or team) are scraped as separate targets; the
queries below sum across them.

## What it exports

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `prefixwise_requests_total` | counter | provider, model, cause | Requests with a verdict; `cause="none"` is a cache hit |
| `prefixwise_prompt_tokens_total` | counter | provider, model, cause | Prompt tokens |
| `prefixwise_cached_tokens_total` | counter | provider, model, cause | Prompt tokens read from the cache |
| `prefixwise_cache_write_tokens_total` | counter | provider, model, cause | Prompt tokens written to the cache, where the provider reports it |
| `prefixwise_avoidable_tokens_total` | counter | provider, model, cause | Tokens that could have been cache reads (waste causes only) |
| `prefixwise_completion_tokens_total` | counter | provider, model, cause | Output tokens |
| `prefixwise_cost_usd_total` | counter | provider, model, cause | Dollars, priced models only (`prefixwise prices`) |
| `prefixwise_avoidable_cost_usd_total` | counter | provider, model, cause | What the avoidable tokens cost as uncached input rather than cache reads |
| `prefixwise_requests_failed_total` | counter | provider, model, error | Upstream errors, cut-off streams, client disconnects (no verdict) |
| `prefixwise_upstream_latency_seconds` | histogram | provider | Upstream time (streams: to the last byte) |
| `prefixwise_overhead_seconds` | histogram | | Time Prefixwise itself adds |
| `prefixwise_kv_events_connected`, `prefixwise_kv_events_*_total` | gauge, counters | | With `--kv-events`: the engine's event stream, lost messages, decode errors, restarts, overflows |
| `prefixwise_kv_events_joining`, `prefixwise_kv_events_stalled` | gauges | | With `--kv-events dns+tcp://`: replicas whose event stream is not connected yet (no cause is claimed from events while above 0), and replicas in DNS whose stream never connected within 30 s (a blocked or wrong port: causes are claimed without them) |
| `prefixwise_records_queued_total`, `_sent_total`, `_dropped_total`, `_rejected_total`, `prefixwise_records_pending` | gauges | | On an edge (`--collector`): records on their way to the collector |
| `prefixwise_ingest_records_total`, `_failures_total`, `_duplicates_total`, `_rejected_total`, `_concurrent_total`, `_unwritten_total` | gauges | | Where the ledger is: records classified, failure rows, retried duplicates, malformed records, turns sent before the compared turn ended, rows the ledger refused (disk full, locked: not recorded) |
| `prefixwise_intake_copies_received_total`, `_dropped_total`, `_rejected_total`, `_judged_total`, `_late_total`, `prefixwise_intake_copies_held` | gauges | | With the copy intake (`collect`): copies gateways sent, dropped because the intake was full, refused as not a copy, judged, judged after a later call (arrived past the window), and held now |
| `prefixwise_auth_errors_total`, `prefixwise_auth_audit_errors_total`, `prefixwise_auth_audit_dropped_total` | gauges | | With keys or an auth plugin: requests refused because an authenticator raised; with an audit hook, hook calls that raised and events dropped because it fell behind |
| `prefixwise_log_records_consumed_total`, `_acked_total`, `_claimed_total`, `_replayed_total`, `prefixwise_log_errors_total`, `prefixwise_log_replaying`, `prefixwise_log_conflicts` | gauges | | With `collect --log`: the record log's consumer |
| `prefixwise_info` | gauge | version, engine | Always 1 |

The `prefixwise_records_*`, `prefixwise_ingest_*`, `prefixwise_log_*`, `prefixwise_intake_*` and `prefixwise_auth_*`
series are gauges, whatever their names end in. Those ending in `_total` count since their process started and drop to zero when it restarts, so query them as you would a counter, with `rate()` or `increase()`; `delta()` would read every restart as a large fall. The others (`prefixwise_records_pending`, `prefixwise_log_replaying`, `prefixwise_log_conflicts`, `prefixwise_intake_copies_held`) are current values: read them as they are.

Counters cover the process's lifetime; Prometheus keeps the history and `rate()` handles
restarts. Labels are bounded on purpose: session, agent and task ids would create a series per
conversation, so they stay in the ledger and `/api/v1` ([API.md](API.md)). The causes are the
19 in the guide's [What it tells you](GUIDE.md#what-it-tells-you).

## Queries

```promql
# Share of prompt tokens served from cache
sum(rate(prefixwise_cached_tokens_total[5m])) / sum(rate(prefixwise_prompt_tokens_total[5m]))

# Avoidable share, and where it comes from
sum(rate(prefixwise_avoidable_tokens_total[5m])) / sum(rate(prefixwise_prompt_tokens_total[5m]))
sum by (cause) (rate(prefixwise_avoidable_tokens_total[1h]))

# Dollars per hour lost to avoidable misses, by cause
sum by (cause) (rate(prefixwise_avoidable_cost_usd_total[1h])) * 3600

# Prefixwise's own overhead, p95
histogram_quantile(0.95, sum by (le) (rate(prefixwise_overhead_seconds_bucket[5m])))
```

## Dashboard and alerts

- **Grafana:** Dashboards → New → Import → upload [`deploy/grafana/prefixwise.json`](../deploy/grafana/prefixwise.json)
  and pick your Prometheus data source. Panels: served from cache (overall and per model),
  avoidable share and dollars per hour, avoidable tokens and dollars by cause, misses by cause,
  spend by model, failures by error, Prefixwise's overhead, upstream latency, and the KV-event
  stream. A `model` variable filters everything.
- **Alerts:** [`deploy/prometheus/prefixwise-rules.yml`](../deploy/prometheus/prefixwise-rules.yml):
  hit rate below 80% for 15 minutes, avoidable share above 10% for 30 minutes, failures above
  5%, and a lost or disconnected KV-event stream. The thresholds are starting points; agent
  workloads usually serve over 90% of prompt tokens from cache.

When an alert fires, `prefixwise report --since 1h` (or `GET /api/v1/findings?since=1h`) says
which causes grew and what to change.
