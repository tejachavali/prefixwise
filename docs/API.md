# Prefixwise API (v1)

`prefixwise serve` serves the API next to the proxy, under `/api/v1`. Ledger metrics share the
same definitions as `prefixwise report`; registered exports use the same readers as the offline
CLI. See [DATA.md](DATA.md).

- **Auth:** with a key file, an auth plugin or `PREFIXWISE_AUTH_TOKEN` configured, send a key in
  `X-Prefixwise-Token` (or `Authorization: Bearer`). Without authentication the API is normally open
  to anyone who can reach the port (localhost by default). Trace export routes require authentication
  even on localhost. See [Auth](#auth).
- **Errors:** 4xx or 5xx with `{"error": {"message": "..."}}`. Unknown metrics, dimensions and
  filters are 400s that name the valid ones.
- **Privacy:** no endpoint returns prompt text or block hashes; rows hold counts, causes,
  timings and your own labels.
- **Stability:** `/api/v1` paths and field names only grow. Metrics may be added; existing
  ones keep their meaning. The older `/ledger`, `/requests/{id}` and `/tasks` keep working.

## Common parameters

| parameter | meaning |
|---|---|
| `metrics=a,b` | which metrics (names from `/metrics`); default: a standard set |
| `since`, `until` | unix seconds, or a duration back from now: `30m`, `24h`, `7d`, `2w` |
| `cause`, `session`, `agent`, `model`, `provider`, `task`, `api`, `status`, `error`, `detail`, `team`, `org`, `project`, `tag`, `edge` | equality filters |

## Endpoints

### `GET /api/v1/apps`

List the server's registered trace exports, just like `prefixwise discover --json`. Names are sorted.
A name means a single regular `trace.jsonl` is registered, **not** that its contents were validated.
This does not scan your machine, run an application or read the ledger.

```sh
# In a private test directory, using the same exported token in both terminals:
export PREFIXWISE_AUTH_TOKEN="$(python -c 'import secrets; print(secrets.token_hex(32))')"
mkdir -p traces
prefixwise serve --mock --registry traces &
server=$!  # wait for the startup banner, then use the same shell:
curl -H "X-Prefixwise-Token: $PREFIXWISE_AUTH_TOKEN" http://127.0.0.1:8080/api/v1/apps
# {"apps": []}
```

```python
import os
from prefixwise.client import Client

client = Client("http://127.0.0.1:8080", token=os.environ["PREFIXWISE_AUTH_TOKEN"])
print(client.discover()["apps"])
```

When finished, stop the example server in its original shell with `kill "$server"`.

The directory is selected only at startup via `serve --registry DIR`. The offline CLI's
`PREFIXWISE_REGISTRY` does **not** expose it. Use a dedicated directory with non-sensitive app names.
An unbound `read` or `admin` credential is required; an org-bound key cannot list a shared registry.
If no authenticator is configured, or a key file or plugin fails to load, `serve --registry` stops
before probing the upstream or opening the ledger. `--allow-unauthenticated` does not override this
requirement. No query parameters are accepted (400).
Disabled registries return 404; inaccessible or over-limit registries (more than 256 entries) return 503.
The Python client takes a server origin, uses HTTPS except on loopback and follows no redirects. HTTP
errors raise `prefixwise.client.ClientError` with `.status`. Network errors propagate to the caller.
See [OpenAPI for trace exports](openapi/traces.json) for the machine-readable contract.

### `GET /api/v1/apps/{app}/observe`

Read measurements for one [named export](opentelemetry.md#named-exports) in the server's registry.
Use the same unbound `read` or `admin` credential as for discovery. The report is the JSON object from
`prefixwise observe --app NAME --json`, not a query against the running proxy's ledger. This works
on an edge with a remote collector too. It gives no diagnostic findings or recommendations.

For example, use a private source checkout as the test directory in the discovery example above.
With that server running, publish a finished synthetic OTLP export under a new name:

```sh
mkdir -m 700 traces/checkout &&
  python examples/agent_trace.py > traces/checkout/.pending &&
  mv traces/checkout/.pending traces/checkout/trace.jsonl
prefixwise observe --registry traces --app checkout --json
curl -H "X-Prefixwise-Token: $PREFIXWISE_AUTH_TOKEN" http://127.0.0.1:8080/api/v1/apps/checkout/observe
```

```python
report = client.observe("checkout")
print(report["workload"]["records"], report["workload"]["failed"])  # 9 6
```

`app`, `source` and `graph` describe the export. `workload`, `execution`, `latency` (nanoseconds)
and `observations` summarize recorded operations. `requests.read` counts calls considered for cache
review, `requests.judged` those with verdicts. `usage.measured` counts calls with paired input and
cached token counts. When none qualify, the three token totals are `null`, not zero.

Use a single name matching `[a-z][a-z0-9-]{0,62}`. Invalid names and query parameters return 400.
There is no file path or GPU CSV option. A disabled registry or missing app returns 404. An unreadable,
incomplete or malformed export returns 422. Discovery checks the layout, not the contents.

### `GET /api/v1/apps/{app}/diagnose`

Diagnose one registered export: the JSON object from `prefixwise diagnose --app NAME --json`, with the
same credential and rules as `observe` above (an enabled registry, an unbound `read` or `admin` key, one
valid name, no query parameters). `review` is the cache review (its `status`, the requests read and
judged, ranked findings and notes), and `findings` the agent patterns with what to test next; the rest
is as in `observe`. Tool names are never shown (the CLI's `--show-tool-names` has no HTTP form), and there
is no GPU CSV option. The app is not run, and nothing is written to the registry or the ledger.

```python
report = client.diagnose("checkout")
print(report["review"]["status"], [f["what"] for f in report["findings"]])
```

To diagnose a trace that is not registered, send it: [`POST /api/v1/diagnose`](#post-apiv1diagnose).

### `GET /api/v1/metrics`
The catalog: every metric's `name`, `unit`, `kind` (sum, ratio, percentile, task) and
`description`, plus the `dimensions` you can group by and the `filters` you can apply.

### `GET /api/v1/summary`
Every metric (or `metrics=`) over the whole ledger or a window.
```json
{"summary": {"requests": 120, "requests_failed": 2, "error_rate": 0.016, "prompt_tokens": 1840000,
             "cached_tokens": 1702000, "cache_hit_rate": 0.925, "avoidable_tokens": 38000,
             "cost_usd": 4.12, "tokens_per_successful_task": 61000.0, "...": "..."}}
```

### `GET /api/v1/breakdown?by=cause`
Metrics per group. `by`: cause, session, agent, model, provider, task, api, status, error,
divergence, detail, waited_on, team, org, project, tag, edge, cache (`hit` or `miss`: at least half the prompt read from the cache, or not), day, hour.
`by=cache&metrics=ttft_ms_p50` sets a streamed answer's time to first token on hits beside misses. A row with no team (org, project, tag, edge) is a
group of its own, keyed null. `order=-avoidable_tokens` sorts (a leading `-` is descending);
`limit=` caps the rows.
```json
{"by": "cause", "rows": [{"cause": "volatile_system", "requests": 14, "avoidable_tokens": 31000, "...": "..."}]}
```

### `GET /api/v1/timeseries?bucket=day`
Like breakdown, by `day` or `hour` (UTC), oldest first.

### `GET /api/v1/requests`
Request rows, newest first: verdict, evidence, token breakdown, timings, status. `limit`
(default 100, max 1000); page back with `before=<next_before>`.
```json
{"requests": [{"id": 812, "request_id": "...", "session_id": "s1", "cause": "none", "evidence": "...",
               "prompt_tokens": 15400, "cached_tokens": 15104, "latency_ms": 1180.4, "status": 200, "...": "..."}],
 "next_before": 812}
```

### `GET /api/v1/requests/{request_id}`
One row, by the `X-Prefixwise-Request-Id` the proxy returned.

### `GET /api/v1/sessions/{session_id}/turns`
One session in order, numbered from 1 (`latest` for the most recent session): each row as
`/requests` gives it, plus `turn`, `hit_rate` (cached over prompt tokens, null without usage) and
`first_changed`, the block where this request's prompt first differs from the request it was compared
with, the session's previous one on the same model and conversation, as `role[position]`: the position
is counted from 0 over the whole prompt in Prefixwise's prefix order: tools, then system, then the
conversation (`messages[n]`, or `tool_results[n]` for a tool result), one position per tool, per system
prompt and per message, not per content block. So `tools[0]` is the first tool and, with six tools and
one system prompt, `messages[7]` is the first message; `a -> b[n]` means the block at n changed kind. On
an append-only hit it is the first block of the new turn; null when nothing diverged and on a
`first_write` or `model_switch`. Rows are in time order, numbered over the whole session.
404 for an unknown session.
```json
{"session_id": "s1", "turns": [{"turn": 3, "cause": "tool_reserialize", "first_changed": "tools[0]",
                                "prompt_tokens": 15400, "cached_tokens": 0, "hit_rate": 0.0, "...": "..."}]}
```

### `GET /api/v1/fixes`
Fixes ranked by the avoidable tokens (and dollars) this ledger attributes to their cause, with
whether the proxy can apply them and the evidence behind them.

### `GET /api/v1/findings`
What `prefixwise report` says, as data: a summary, the avoidable-waste causes with a plain
explanation and the fix for each, expected misses, and failures. `since`/`until` narrow it.

`first` is the one decision the report leads with. Its `status` is `change` (the avoidable cause that cost most, its
`fix`, and an `example` request), `test` (nothing wasted, one thing worth a test), `none_needed` (every request
judged, nothing to change) or `not_determined` (`gaps` says what the report could not judge). `covers` says what the
findings cover: the window, the times of the first and last request, the models, and the dates of the price tables.
It does not say which work the requests were. `cached_count_missing` counts the answered requests whose usage had no
cached-token count, whatever their cause (on rows recorded before this was kept, only those with no other cause), and
`impossible_counts` those with more cached tokens than prompt tokens. Either one rules out `none_needed`.
`usage_only` (omitted when zero) counts the requests imported from a usage log's lines, which hold no request body: they are in the
totals, were not judged, are in no cause's count but `unknown`'s, and rule out `none_needed` too. With usage-only rows
and missing or impossible cache counts, the findings' `summary.cache_hit_rate`, `summary.cache_hit_rate_if_fixed`
and `bill` are null: the cache share and bill split are unknown. Costs based on these counts are estimates.
The ledger stores a missing count as zero with an evidence note. Raw ledger totals, rollups, metrics and exports
sum the available counts without measuring coverage: their zeros do not prove a cache miss. Use the report's
`findings.cached_count_missing` and `impossible_counts` before interpreting a ratio. The text report omits
group percentages for an incomplete window because rollups have no per-group coverage. `waste` is
ordered by tokens; `first.ranked_by` says whether the decision was made by `cost` or by `tokens`.

### `GET /api/v1/prices`
The dated price table behind the dollar metrics, and the files it came from.

### Python: submit JSON

With the authenticated loopback `prefixwise serve --mock` from the discovery example still running,
try two synthetic request bodies. This sends them to Prefixwise, not to a model. Only the task
outcome writes to the test ledger.

```python
import os
from prefixwise.client import Client

client = Client("http://127.0.0.1:8080", token=os.environ["PREFIXWISE_AUTH_TOKEN"])
previous = {"model": "m", "messages": [{"role": "system", "content": "Today is 2026-11-06."}]}
current = {"model": "m", "messages": [{"role": "system", "content": "Today is 2026-11-07."}]}
why = client.explain(previous, current)["explanation"]
print(why["cause"], why["cached_tokens"])  # volatile_system None
client.set_task_outcome("fix-bug-1", success=True)
```

Each method returns the response object below. Pass JSON objects, not filenames or encoded JSON.
`explain` and `copies` transmit request content: use a trusted server and omit credentials from copies.

| Client call | POST under `/api/v1` | Success |
|---|---|---|
| `set_task_outcome(task_id, success)` | `/tasks` | 200; replaces a previous outcome |
| `explain(previous, current, current_usage=usage)` | `/explain` | 200; omit `current_usage` for an offline comparison, not observed cache counts |
| `ingest([record.to_dict()])` | `/ingest` | 200; check `rejected` and `duplicates` |
| `copies(copy)` or `copies([copy])` | `/copies` | 202 on `prefixwise collect`; check `queued`, `dropped` and `rejected`, not a commit receipt |
| `set_scenario(name)` | `/check/scenario` | 200 under `prefixwise check` only; changes the shared default session |

The client makes **one attempt**, without redirects or retries. Unexpected HTTP status codes raise
`ClientError` with `.status`. Invalid inputs and malformed replies raise `ValueError`. For example,
submission replies cannot repeat JSON keys, contain non-finite numbers or report counts that do not
add up to the submitted batch size. Transport failures raise `OSError`. A lost or unreadable reply
does not mean the write failed. In particular, sending a copy twice can record it twice.

### `POST /api/v1/tasks`
`{"task_id": "fix-bug-1", "success": true, "source": "test"}` records a task outcome. `success` must be a
JSON boolean. Omit `source` for an unsourced label or use exactly `test`, `ticket` or `human`. Both this
endpoint and `POST /tasks` require ledger-wide `ingest` access. Invalid task fields, including a malformed
`source`, return 400. Extra fields are ignored as before: `replace` does not enable an HTTP correction.
Conflicts involving a sourced result still return 409. A sourced write returns `ok`, `success` and `source`;
the legacy unsourced reply still includes the task ID. Correct or reopen a result
[locally](DATA.md#correct-or-reopen-a-task) instead.

### `POST /api/v1/ingest`

Turn records from an edge (`prefixwise.transport`; see `docs/specs/hyperscale.md`): `{"records": [<TurnRecord.to_dict()>, ...]}`, at most 1,000 per call. Answers `{"accepted": n, "duplicates": d, "rejected": [{"index": i, "error": "..."}]}`: a request id already ingested is a duplicate (a retried batch adds no rows while the collector runs; the last 200,000 ids are kept in memory), a malformed record is named by index and skipped, and a record the collector fails on becomes a `not_recorded` row. A record with `shed` set (an edge under load kept the turn's usage, timing and labels and skipped its fingerprints, as it did for that fraction of turns) becomes a row with its tokens and cost and no verdict: cause `unknown`, detail `shed_under_load` (counted in `/health` `ingest.shed`). It answers once the batch's rows are committed; if the ledger refused any (disk full, locked) it answers 500, and sending the batch again writes those rows as first judged. A row refused for its own value (a number SQLite cannot store) would be refused every time: it is counted (`/health` `ingest.unwritten`) and reported on the collector's stderr, and the batch is answered without it. Served only by a collector (`prefixwise collect`, or a proxy with its own ledger); an edge answers 404 with its collector's URL. Needs the `ingest` scope (see [Auth](#auth)).

### `POST /api/v1/copies`

A gateway's copies of its calls, sent after each response (`prefixwise.intake`; [GUIDE: gateways in other languages](GUIDE.md#gateways-in-other-languages-send-a-copy-of-each-call)): a JSON array of copies, one copy, or NDJSON. Each copy has the shape of an `import gateway` log line: `request` (the body as sent upstream), `response` (with `usage`), `start_time` and `end_time`, `request_headers` (session, agent, task, owner and tag, `traceparent`), `status`, `provider`; where the headers name none, the request body's `session_id`, `agent_id`, `task_id`, then the copy's own `session_id`, `agent_id`, `task_id`, `org`, `team`, `project`, `tag`, `traceparent` and `tracestate` fields; `edge`, the sender's name and optional version (not one of Prefixwise's own edge names). Answers 202 at once with `{"queued": n, "dropped": d, "rejected": r}`: `dropped`, the intake was full (20,000 copies or 256 MB of their JSON held: `PREFIXWISE_INTAKE_COPIES`, `PREFIXWISE_INTAKE_BYTES`); `rejected`, not a copy (no request body, response object or start time). A body that is not JSON or NDJSON is a 400 (one NDJSON line that is not JSON is enough), and one over 32 MiB (`PREFIXWISE_MAX_BODY_BYTES`) a 413: nothing of it is queued. A copy with an error status (400 or more) needs no response object: its row is a failed request's. Each copy is held `PREFIXWISE_INTAKE_WINDOW` seconds (default 2), then judged in the order of the calls' own times; the rows go to the collector's ledger as the copy's `edge`, else `prefixwise-intake/<version>`. With `prefixwise collect --otel`, each becomes a span, in the gateway's trace when the copy carries its `traceparent`. `/health` shows `intake` (received, rejected, dropped, held, held_bytes, judged, failed, late, window_seconds; with `--intake-workers`, also lost, restarts, errors, `workers` (each one's id, state: starting, running or restarting, restarts, restarts_recent (within 5 minutes), failures_in_a_row, last_error: the exception's class or `exit code N`, never its message) and `degraded`, true while a worker has failed 3 times in a row or restarted 3 times within 5 minutes; the counts add up across restarts: received = judged + failed + dropped + rejected + lost + held). A copy, record or log line whose usage holds a count that is negative, not finite or over 10^12 is refused. Served only by `prefixwise collect`; a proxy or an edge answers 404. Needs the `ingest` scope (see [Auth](#auth)).

### `POST /api/v1/explain`
`{"previous": <request body>, "current": <request body>, "current_usage": {...}?}`: why would
(or did) the cache miss between two requests? The same classifier as the proxy, offline.

### `POST /api/v1/diagnose`
`{"trace": "<export>"}`: diagnose one export you already hold, sent as text in the body: one OTLP JSON
document, or JSONL of spans or ledger rows. The answer is the JSON object from
`prefixwise diagnose FILE --json` for the same bytes (`app` is `"file"`). Only `trace` is accepted, never
a path, a name or an option (400 otherwise). The trace is read in memory within the offline reader's
limits and not kept: over 8 MiB is a 413, and input that is not one finished export of one scope, or has
too many records, a 422 with a fixed message that names no path and repeats nothing of the trace. Tool
names are never shown. It needs no registry and no ledger here, and the `read` scope; a key bound to an
org may use it, since the answer holds only what it sent.

```python
from pathlib import Path
report = client.diagnose_trace(Path("trace.jsonl").read_text())
```

### `POST /api/v1/check/scenario`
`{"name": "<scenario>"}`: under `prefixwise check` only (404 otherwise), names the scenario that
requests without a session id of their own are recorded under from now on. The bundled pytest plugin
posts each test's node id here.

## Auth

Every server, `prefixwise serve` and `prefixwise collect`, checks each request but `/health` before reading its
body. A request names its caller with a credential; the server finds the key it belongs to and checks that the key
has the scope the route needs.

**Where keys come from**, tried in this order (the first that recognises the credential decides):

1. `--auth-plugin NAME` (repeatable): your own authenticator, for example one that checks your identity
   provider's tokens. `NAME` is an entry point in the group `prefixwise.auth`, or `module:callable`. The callable
   takes no arguments, reads its own settings from the environment, and returns an object with
   `authenticate(request)` (and optionally `audit(event)`); see `prefixwise.auth`. It is loaded once at start; if
   it fails to load, the server does not start.
2. `--keys-file PATH` (or `PREFIXWISE_KEYS_FILE`): keys made with `prefixwise keys new`. The file holds each
   key's SHA-256, never the key. It is read again within a second of changing, and on `SIGHUP`; if the new file
   is broken, the keys loaded before stay in use and the server says so once.
3. `PREFIXWISE_AUTH_TOKEN`: one key, id `legacy`, with every scope. It works as it always has.

With none of these, every request is let through: that is the default on localhost. On a Unix socket
(`--unix-socket`) with none of these, the socket file's permissions are the access control.

**Credentials.** `X-Prefixwise-Token: <key>` works on every route. `Authorization: Bearer <key>` works on the routes
Prefixwise answers itself (every row below but `proxy`): the API, `/metrics` (as Prometheus sends it), `/ledger`,
`/requests/{id}`, `/engine` and `/tasks`. On a `proxy` route `Authorization` belongs to the provider: Prefixwise
never reads it there and forwards it untouched. A request that sends `X-Prefixwise-Token` or `X-Prefixwise-Org` twice
is a 400. Cookie names starting `pw_`, `__Host-pw_` or `__Secure-pw_` (any case) are reserved for Prefixwise's own
credentials: such cookies are never forwarded upstream.

Under mTLS (`--tls-client-ca`), a key can also be a client certificate, with no token: a key's `cert_cn` matches a
certificate whose one common name is that (a certificate with two common names matches none), and its `cert_dn`
matches a certificate whose whole subject is that RFC 4514 name (`CN=router,O=Example`, compared attribute by
attribute, in any order). A `cert_cn` cannot hold `=` or `,`. A token that is no key's is a 401, whatever certificate
came with it.

**Scopes.** `proxy` (model traffic forwarded to a provider), `ingest` (anything that writes the ledger), `read`
(reads, and POSTs that compute but write nothing), `admin` (everything; it implies the other three). Each route
needs exactly one. The first row that matches a request is its route; `{id}` is one path segment, a trailing `/*` is
that path and anything under it. A request's path is made normal first, the same way for the check and for answering
it: runs of slashes count as one and a trailing slash is dropped (`//metrics/` is `GET /metrics`). A path forwarded
to the provider may not hold a backslash (raw or `%5C`), an encoded slash (`%2F`), an encoded `%` (`%25`, so `%252e%252e` is refused) or a `.` or `..` segment: that is a 400.

| route | scope | org |
|---|---|---|
| `GET /health` | open | none |
| `HEAD /health` | open | none |
| `GET /metrics` | read | refuse |
| `GET /engine` | read | refuse |
| `GET /ledger` | read | refuse |
| `GET /requests/{id}` | read | filter |
| `GET /api/v1` | read | none |
| `GET /api/v1/metrics` | read | none |
| `GET /api/v1/prices` | read | none |
| `GET /api/v1/summary` | read | filter |
| `GET /api/v1/breakdown` | read | filter |
| `GET /api/v1/timeseries` | read | filter |
| `GET /api/v1/requests` | read | filter |
| `GET /api/v1/requests/{id}` | read | filter |
| `GET /api/v1/sessions/{id}/turns` | read | filter |
| `GET /api/v1/fixes` | read | refuse |
| `GET /api/v1/findings` | read | refuse |
| `GET /api/v1/apps` | read | refuse |
| `GET /api/v1/apps/{id}/observe` | read | refuse |
| `GET /api/v1/apps/{id}/diagnose` | read | refuse |
| `GET /api/v1/*` | read | refuse |
| `POST /api/v1/explain` | read | none |
| `POST /api/v1/diagnose` | read | none |
| `POST /api/v1/ingest` | ingest | bind |
| `POST /api/v1/copies` | ingest | bind |
| `POST /api/v1/tasks` | ingest | refuse |
| `POST /tasks` | ingest | refuse |
| `POST /api/v1/*` | admin | refuse |
| `* *` | proxy | inference |

`POST /api/v1/*` takes in `POST /api/v1/check/scenario` (it renames the session of later requests, so it is
`admin`) and `POST /api/v1` itself, which is answered 404 and never forwarded. `* *` is every other method and path:
model traffic (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, Azure's, Google's and Gemini's paths) and
anything else forwarded to the provider (`/v1/models`, files, batches). **A `proxy` key that is bound to no org reaches
every provider path and method this way, with `PREFIXWISE_API_KEY` when it is set**: listing and deleting files,
reading stored responses, the provider's admin endpoints. Give `proxy` only to callers you would give that key.

**Org binding.** A key that an auth plugin binds to an org (the key file has no org field: its keys are bound to
none) is held to that org, by the route's `org` rule above. The org must be a label, as a row stores it (at most 64
letters, digits, `_`, `.` or `-`); a plugin that returns any other org gets that request a 401 `auth_error`, as when it
raises:

- `filter`: only that org's rows are read; an `org=` naming another org is 403 `org_mismatch`.
- `bind`: records and copies that name no org get the key's; a request with one that names another org (a copy's
  `X-Prefixwise-Org` header, else its `org` field) is refused whole (403 `org_mismatch`), so nothing of it is
  written.
- `inference`: only model calls (the paths above that Prefixwise judges) and `GET /v1/models` are forwarded, and are
  recorded with `X-Prefixwise-Org` set to the key's org, whatever the client sent. Any other provider path is 403
  `route_not_allowed`.
- `refuse`: the answer would cover every org (Prometheus counters, the fix and findings reports, task outcomes,
  which are not kept per org), so the key gets 403 `org_mismatch`.
- `none`: nothing of any org's is in the answer.

Conversations are the org's own too: a request sent with a bound key is compared only with that org's earlier
requests, so the same session id (or no session id) in two orgs is two conversations, and one org's requests can
neither show nor change how another org's are judged. The same holds for the provider's own ids a request names: a
message thread another org started, or another org's `previous_response_id`, is unknown to it, as an id never
issued. A key bound to no org is a namespace of its own. A session id with a control character in it is a 400. Rows
keep the session id as sent, beside their org.

**Errors.** `{"error": {"type": "prefixwise_proxy_error", "status": 401, "code": "unauthenticated", "message": ...}}`.
The codes are stable:

| status | code | meaning |
|---|---|---|
| 401 | `unauthenticated` | no credential, or one no authenticator recognises |
| 401 | `key_expired` | a key-file key past its `expires` |
| 401 | `key_disabled` | a key-file key that was revoked |
| 401 | `auth_error` | an authenticator failed (counted in `prefixwise_auth_errors_total`; no detail is sent) |
| 403 | `insufficient_scope` | the key lacks the route's scope |
| 403 | `org_mismatch` | an org-bound key reached past its org |
| 403 | `route_not_allowed` | an org-bound key asked for a provider path that is not a model call |
| 429 | `rate_limited` | a plugin limits the key; `Retry-After` says when to try again |
| 429 | `too_many_uploads` | the key is already sending `PREFIXWISE_MAX_UPLOADS_PER_KEY` request bodies at once; `Retry-After: 1` |
| 503 | a plugin's own | a plugin cannot check credentials right now (its key store is stale, say) and fails closed; `Retry-After` when it gives one |

A plugin may refuse with its own codes, with status 401, 403, 429 or 503. What a plugin imports from
`prefixwise.auth` (`__all__`): `SCOPES`, `Principal`, `AuthRequest`, `AuthError`, `Authenticator`, `AuditEvent`,
`ENTRY_POINT_GROUP`, `ROUTES`, `route_for`, `Headers`, `presented_token`, `new_token` and `token_sha256`.

**Audit.** After each response is written, every authenticator with an `audit(event)` method gets an event: time,
key id, org, how the caller proved who they are (`via`), method, route, status and the client's address. The key,
org and `via` are there for a refusal too (a key without the scope, a revoked key). The route is the table's row
(`/api/v1/requests/{id}`), or, for a path only a `*` row matched, the path cut to 256 characters. Never a query
string, a body or a credential. The calls happen on a background thread, never on the request; what they raise is
counted in `/metrics` as `prefixwise_auth_audit_errors_total`. When the hooks fall `PREFIXWISE_AUTH_AUDIT_QUEUE`
events behind (default 10,000), events are dropped, counted as `prefixwise_auth_audit_dropped_total`, and the hooks
get one event saying how many (`dropped`, with an empty method and path and status 0), so the gap shows in their log.

**Connections.** A server serves at most `PREFIXWISE_MAX_CONNECTIONS` connections at once (default 1,024), and at most
`PREFIXWISE_MAX_CONNECTIONS_PER_IP` from one client address (default 64 on a server listening beyond localhost, off on
localhost, where every client is 127.0.0.1; 0 turns it off). Past the per-address cap, that address's oldest connection
that has not yet sent a whole request is closed to make room; past the total, the oldest such connection of the
address holding the most of them, so a flood of idle connections sheds its own, not a slow client's that came
earlier, and other clients are still served; only when every connection is busy with a request is the new one closed instead. A connection has
`PREFIXWISE_HEADER_TIMEOUT_SECONDS` (default 5) for each read of its request line and headers, then
`PREFIXWISE_CLIENT_TIMEOUT` for the rest. A request body must arrive within `PREFIXWISE_BODY_SECONDS` (default 30)
plus a second for each `PREFIXWISE_MIN_BODY_BYTES_PER_SECOND` bytes received (default 65,536), however the client
spaces its bytes; a body that falls behind has its connection closed. One key may be sending at most
`PREFIXWISE_MAX_UPLOADS_PER_KEY` request bodies at once (default a quarter of `PREFIXWISE_MAX_CONNECTIONS`; 0 turns
it off); past that its next request with a body is 429 `too_many_uploads`. Responses being streamed back do not
count. So a valid key cannot hold connections by sending bodies slowly. A TLS handshake must finish within `PREFIXWISE_TLS_HANDSHAKE_SECONDS`
(default 10) in all.

**Cost.** Checking a key is a SHA-256 and a dictionary lookup, with no disk or network on the request path.

## Raw data

`prefixwise export [--format jsonl|csv] [--since 7d] [--where session=s1] [-o FILE]` writes
every row, oldest first, for spreadsheets, notebooks or a warehouse.

## Python helpers

For tools that read a Prefixwise ledger or reuse its price table, without its private helpers.

### Reconcile a bill by customer, feature and team (Python v1)

`prefixwise.allocation.reconcile` compares a bill you supply with recorded request costs. It runs locally on an
open `Ledger`; it does not fetch a bill or change the metrics API. Use a bill covering **all providers and requests
for one org** in the same interval. For example, a paid failure followed by a retry:

```python
import json
from prefixwise import Ledger
from prefixwise.allocation import reconcile
from prefixwise.ledger import LedgerEntry

ledger = Ledger()  # in memory
for request, cost, error in [("first", 0.10, "upstream_dropped"), ("retry", 0.20, None)]:
    ledger.record(LedgerEntry(session_id="example", agent_id="agent", provider="example", model="example",
                              cause="none", prompt_tokens=100, cached_tokens=0, avoidable_tokens=0,
                              avoidable_cost=None, task_id="job", request_id=request, error=error,
                              org="store", team="support", cost=cost), at=10)

bill = {"org": "store", "since": 10, "until": 20, "currency": "USD", "total": "0.30"}
assignments = [{"org": "store", "request_id": request, "customer": "shop", "feature": "search"}
               for request in ("first", "retry")]
r = reconcile(ledger, org="store", ledger_currency="USD", bill=bill, assignments=assignments)
assert r["status"] == "match" and r["bill_minus_cost"] == "0"
assert r["by_customer"]["customer_1"]["total_cost"] == "0.3"
print(json.dumps(r["observed"]))
# {"requests": 2, "requests_priced": 2, "requests_unpriced": 0, "priced_cost": "0.3", "total_cost": "0.3"}
ledger.close()
```

**Inputs.** `Bill` and `Assignment` are JSON objects with the keys above. `since` is inclusive, `until` exclusive
(Unix seconds, `recorded_at`). Use a plain nonnegative decimal string for `total`, not a float. Declare the
ledger unit explicitly: `LedgerEntry.cost` is USD, not cents or avoidable cost. Both currencies must be `USD`;
the org must be a nonempty [owner label](#auth) and match the bill and assignments. A missing or duplicate
request ID in the selection, invalid bill, duplicate assignment or assignment outside the selection raises
`ValueError`. Omit `assignments` or individual rows when labels are unknown; use `null` for one missing dimension.
The ledger supplies `team`. Customer and feature aren't inferred from session, agent or project names.

**Report JSON.** `schema_version` is `1`. `currency`, `since`, `until` and `bill_total` describe the comparison.
`observed` and every group in `by_customer`, `by_feature` and `by_team` have the five fields printed above.
Each breakdown partitions the same spend; don't add the three together. Within each dimension, distinct labels
get numbered aliases in ledger insertion order, e.g. `team_1`. These are local to the report, not stable IDs.
Missing or blank labels appear under `unassigned`. Neither the original labels nor request IDs are returned.

- Every distinct request counts once, including priced errors and retries. Task IDs and outcomes don't change spend.
- `priced_cost` sums only usable prices, or is `null` if none. Missing, negative, nonnumeric or nonfinite costs count
  as unpriced. An empty selection or any unpriced request leaves `total_cost` unknown (`null`) for the affected
  totals. The report then has `status: "unknown"` and `bill_minus_cost: null`, even if the subtotal equals the bill.
- Otherwise `bill_minus_cost` is the signed difference (positive when the bill is larger); `status` is `"match"`
  for exactly zero or `"mismatch"` otherwise. Money is returned as decimal strings. Sums use the round-trip decimal
  spelling of each stored SQLite number with no cent rounding. They cannot recover precision lost before storage.
  A match compares recorded amounts only; it cannot establish complete capture or account for taxes or credits.

### Other Python helpers

**One price rate.** `PriceTable.load().rate(model, kind, prompt_tokens=0, lifetime=None)` gives the USD per 1M
tokens `model` is billed for one kind of token, by the rules a request's cost uses: an endpoint's or zone's premium
(`us.anthropic.claude-sonnet-5-5` is 1.1x the global rate), the long-prompt tier when `prompt_tokens`, the whole
prompt, is above the row's `above_prompt_tokens`, and a rate written as `"input"` read as the input rate. `None` when
the model or that rate is not known.

```python
from prefixwise.pricing import PriceTable

prices = PriceTable.load()                                        # built-in rates, then PREFIXWISE_PRICES
prices.rate("claude-sonnet-5-5", "cache_write", lifetime="1h")    # 4.0
prices.rate("gpt-5.6-terra", "cache_write", 300_000, "12h")       # 10.0 (above 272K)
prices.rate("gpt-5.6-terra", "cache_read")                        # 0.2
```

- `kind`: `"input"`, `"output"`, `"cache_read"` or `"cache_write"`.
- `lifetime` (`cache_write` only):
  - `"5m"` or `"1h"`: Anthropic's. `"5m"` on a row with one write rate (an OpenAI row) gives that rate, its 30-minute one, not `None`;
  - `"30m"` or `"12h"`: OpenAI's (a row without a 12-hour rate gives its 30-minute one);
  - `None`: a write count whose lifetime the usage doesn't give. It's priced at the row's single write rate, else its 5-minute rate, as through an OpenAI-compatible gateway. The collector prices such a count from Claude at the 1-hour rate when every `cache_control` marker the request sent asked for `"ttl": "1h"` (#247), so pass `"1h"` to match the ledger on those rows; with mixed markers it stays at the 5-minute rate.
- **A rate the row doesn't have:** you get `None` (`"30m"` on a Claude row, `"1h"` on an OpenAI one).
- **Errors:** another kind or lifetime raises `ValueError`.

**Learned cache lifetime from a ledger path.** `prefixwise.lifetime.from_ledger(ledger, since=None, until=None)`
gives, per `(provider, model)`, the cache lifetime this ledger has seen (`Observed`: `alive_up_to`, `cold_from`, and
the evidence counts), for models with enough evidence. These are the same figures the collector judges expiries by
when no TTL is stated.

- **What `ledger` can be:** an open `Ledger`, or a ledger file's path (`str` or `os.PathLike`).
- **A path is opened read-only.** No file is created and nothing is migrated, so it's safe beside a running collector. SQLite may leave a WAL database's `-wal` and `-shm` files. A `?` or `#` in the path is part of the file's name.
- **Bad path:** a path with no file raises `FileNotFoundError`.
- **Old ledger:** a ledger older than schema 8 (no `lifetime_evidence` column) raises `sqlite3.OperationalError`.
- **Time bounds:** `since` and `until` bound `recorded_at`, in Unix seconds.

```python
from prefixwise import lifetime

for (provider, model), seen in lifetime.from_ledger("prefixwise.db").items():
    print(provider, model, seen.alive_up_to, seen.cold_from)
```
