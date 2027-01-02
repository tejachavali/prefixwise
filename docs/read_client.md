# Read a Prefixwise ledger from Python

`prefixwise.client.Client` reads the [v1 HTTP API](API.md) of an existing `prefixwise serve` or
`prefixwise collect` process. Use the origin of the server **holding the ledger**, not an edge
that sends its records elsewhere. Use a Prefixwise read token, not a provider key.

```python
import os
from prefixwise.client import Client, ClientError

client = Client("http://127.0.0.1:8080", token=os.environ["PREFIXWISE_AUTH_TOKEN"], timeout=10)
print(client.index()["version"])
print(client.metrics()["filters"])

window = client.summary(since="24h", metrics=["requests_all", "cache_hit_rate"])["summary"]
rate = window["cache_hit_rate"]
print("Cache hit rate:", "unknown" if rate is None else f"{rate:.1%}")

for row in client.breakdown("model", metrics=["requests", "avoidable_tokens"],
                            order="-avoidable_tokens", limit=5)["rows"]:
    print(row["model"], row["avoidable_tokens"])
```

Each call makes one GET and returns the JSON object as a dictionary. The return annotations describe
its fields; extra server fields are kept. JSON `null` becomes `None`, **not** zero. For example,
with no matching rows even `summary()["summary"]["requests_all"]` is `None`; a measured hit rate
of `0.0` is different from a rate with no observed denominator. A recommendation is a prediction,
not an observed saving. Reading one does not apply a fix.

## Methods

Paths below are relative to `/api/v1`. Options after `*` in Python help are keyword-only;
use `help(Client.requests)` to inspect a signature.

| Method | GET | Response fields |
|---|---|---|
| `index()` | `/api/v1` itself | `version`, `endpoints` (advertised routes, not a grant of access) |
| `metrics()` | `/metrics` | `version`, `metrics` (name, unit, description, kind), `dimensions`, `filters` |
| `summary()` | `/summary` | `summary`: selected metric names to values; default all metrics |
| `breakdown(by="cause")` | `/breakdown` | `by`, `rows`: one per group, each with the grouping field and metrics |
| `timeseries(bucket="day")` | `/timeseries` | `by`, `rows`: UTC `day` or `hour`, oldest first by default |
| `requests()` | `/requests` | `requests`: newest row first; `next_before`: integer cursor or `None` |
| `request(request_id)` | `/requests/{request_id}` | `request`: one row by its string `request_id`, not its integer `id` |
| `session_turns(session_id="latest")` | `/sessions/{session_id}/turns` | `session_id`, `turns`: time-ordered rows with `turn`, `hit_rate`, `first_changed` |
| `fixes()` | `/fixes` | `recommendations`, `requests_rewritten_by_fixes`, `auto_breakpoints` |
| `findings()` | `/findings` | `findings`: report data for the ledger or time window |
| `prices()` | `/prices` | `as_of`, `sources`, `models` |

The existing `discover()` and `observe(app)` read [registered trace exports](API.md#get-apiv1apps),
not the live ledger, and so does `diagnose(app)`. `diagnose_trace(text)` diagnoses an export you hold
([`POST /api/v1/diagnose`](API.md#post-apiv1diagnose)): the server reads it in memory and keeps nothing.

- `summary`, `breakdown`, `timeseries`, `requests` and `findings` take `since` (inclusive) and
  `until` (exclusive): Unix seconds or a duration back from the server's current time (`30m`, `24h`,
  `7d`, `2w`). `session_turns` takes only `since`; turn numbers still refer to the whole session.
- `summary`, `breakdown`, `timeseries` and `requests` take `filters`, a mapping of equality tests
  combined with AND. Use `cause`, `session`, `agent`, `model`, `provider`, `task`, `api`, `status`,
  `error`, `detail`, `team`, `org`, `project` or `edge`. Pass strings or integers (`status` must
  represent an integer). Unknown filter names raise `ValueError` rather than being silently ignored.
  Pass raw values, including spaces, `+`, `&` or Unicode; the client encodes the query.
- `summary`, `breakdown` and `timeseries` take `metrics`, a sequence of names or a comma-separated
  string. Omission or an empty selection uses the server default: all for summary, a standard subset
  for groups. Grouped reads take `order` (a returned field, prefixed with `-` for descending) and
  `limit` (default 1000). A missing grouping label can appear as a `None` group.
- `requests` takes `limit` (default 100) and `before`. The server clamps limits to 1–1000. Keep the
  same filters and fixed time bounds across pages. Stop at `None`; passing `before=None` starts over.

```python
before = None
while True:
    page = client.requests(filters={"status": 503}, limit=50, before=before)
    for row in page["requests"]:
        print(row["request_id"], row["error"])
    before = page["next_before"]
    if before is None:
        break

try:
    session = client.session_turns()  # most recent session visible to this key
except ClientError as exc:
    if exc.status != 404:
        raise
    print("No visible session")
else:
    print(session["session_id"], len(session["turns"]))
```

## IDs, permissions and errors

Pass raw IDs, never pre-encoded paths. The server does not URL-decode path IDs. `request` and
`session_turns` therefore accept one nonempty literal segment: ASCII letters, digits and
`-._~!$&'()*+,;=:@` except `.` and `..` alone. For example `chat:1+test` works. Spaces, `/`, `?`,
`#`, `%`, backslashes, controls and non-ASCII characters raise `ValueError` before sending; encoding
these could select a different row. `latest` is reserved by the session route. To list requests for
a literal session name, including one with a slash or named `latest`, use `requests(filters={"session": name})`.

Use HTTPS except on loopback. The client sends `X-Prefixwise-Token` directly to the specified origin;
no redirects, environment proxies or automatic retries. Non-200 HTTP responses raise `ClientError`
with `.status`, not the response body. A malformed or incomplete JSON response to a ledger read
raises `ValueError`; network errors such as connection refusal and timeout propagate.

- `400`: e.g. unknown metric, dimension, invalid time or bucket. Check `metrics()`.
- `401`: unrecognized token. `403`: missing read scope, a conflicting `org` filter, or an org-bound
  key reading shared data (`fixes`, `findings`, registered exports). An org-bound key sees only its
  org's rows, including when resolving `latest`.
- `404`: no visible request or session, including another org's row or a session with no turns in
  the requested window. `409`: this edge sends its records to a separate collector.
