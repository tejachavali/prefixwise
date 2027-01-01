# OpenTelemetry

Prefixwise can export one span per request it records, so the reason a request missed the
prompt cache sits next to the rest of your traces (Jaeger, Tempo, Honeycomb, Datadog, Langfuse,
Phoenix, or anything that takes OTLP). Attribute names follow OpenTelemetry's GenAI semantic
conventions as of November 2026 (the Anthropic and OpenAI pages of
[semantic-conventions-genai](https://github.com/open-telemetry/semantic-conventions-genai));
those conventions are still in development and may change.

## Turning it on

| Where | How | Where spans go |
|---|---|---|
| Proxy | `prefixwise serve --otel` (or `PREFIXWISE_OTEL=1`) | OTLP, set up by Prefixwise (below) |
| `prefixwise run` | `prefixwise run --otel -- <agent>` | OTLP, set up by Prefixwise |
| `prefixwise.wrap`, LiteLLM callback | `PREFIXWISE_OTEL=1` in the environment | your app's tracer provider |

**Inside your app** (wrap, LiteLLM), Prefixwise never installs a tracer provider: spans go to
the one your app configures, whenever it configures it, with its exporters and sampling. If the
app configures none, spans go nowhere.

**As its own process** (`serve`, `run`), Prefixwise is the application, so it sets up the
exporter, from the standard variables:

```bash
pip install 'prefixwise[otel]'
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 prefixwise serve --upstream https://api.anthropic.com --otel
```

- `OTEL_EXPORTER_OTLP_ENDPOINT` / `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, headers, timeouts: as
  the OpenTelemetry SDK reads them. Default `http://localhost:4318`.
- `OTEL_EXPORTER_OTLP_PROTOCOL=grpc`: OTLP over gRPC (needs `pip install
  opentelemetry-exporter-otlp-proto-grpc`; default HTTP/protobuf).
- `OTEL_TRACES_EXPORTER=console` prints spans; `none` turns export off.
- `service.name` is `prefixwise` unless `OTEL_SERVICE_NAME` or `OTEL_RESOURCE_ATTRIBUTES` sets it.

The startup banner says where spans go. A bad `PREFIXWISE_OTEL` value turns export off with a
notice; it never stops the proxy or your app.

## Two modes

- **`PREFIXWISE_OTEL=1`** (`genai`): a GenAI client span per request, plus Prefixwise's
  attributes. Use it when nothing else traces these LLM calls, e.g. behind the proxy.
- **`PREFIXWISE_OTEL=cause`**: a separate INTERNAL span `prefixwise.cache` with only
  Prefixwise's attributes, no `gen_ai.*`. Use it when your app's own instrumentation already
  emits the GenAI span for the call, so dashboards that sum `gen_ai.usage.*` do not count
  tokens twice.

## Attributes

| Attribute | Value |
|---|---|
| span name, kind | `chat {model}`, CLIENT (`prefixwise.cache`, INTERNAL in `cause` mode); `generate_content {model}` for Gemini's own API through the proxy |
| `gen_ai.operation.name` | `chat`; `generate_content` for Gemini's own API (`generateContent`, `streamGenerateContent`) |
| `gen_ai.provider.name` | the well-known value for the actual provider when Prefixwise knows it: `anthropic`, `openai`, `aws.bedrock`, `gcp.vertex_ai`, `azure.ai.openai`, `groq`, `deepseek`, `mistral`, `x_ai`, ... (from LiteLLM's provider, or the proxy's upstream host; Gemini through the proxy: `gcp.gemini` on the Gemini API's paths, `gcp.vertex_ai` on Vertex AI's); otherwise `openai` for OpenAI-compatible servers (vLLM, SGLang) and `anthropic` for Anthropic's format |
| `openai.api.type`, `openai.request/response.service_tier` | OpenAI only: `chat_completions` or `responses`; the tier when sent or returned |
| `server.address`, `server.port` | the proxy's upstream (not set in process, where Prefixwise does not see the URL) |
| `gen_ai.request.model`, `.max_tokens`, `.seed`, `.choice.count` (when not 1), `.previous_response.id`, `.stream` (only when streaming) | from the request (Gemini: the model from the URL, and `generationConfig`'s `maxOutputTokens`, `seed` and `candidateCount`) |
| `gen_ai.response.model`, `.id`, `.finish_reasons` | from the response (Gemini: `modelVersion`, `responseId` and each candidate's `finishReason`, on a stream from its chunks) |
| `gen_ai.usage.input_tokens` | all prompt tokens, cache reads and writes included (for Anthropic, `input_tokens + cache_read + cache_creation`, as the spec computes it). Set only when the provider reported usage |
| `gen_ai.usage.cache_read.input_tokens`, `gen_ai.usage.cache_write.input_tokens` | when non-zero |
| `gen_ai.usage.output_tokens` | |
| Gemini's usage | from `usageMetadata` (a stream's last chunk that carries one): input is `promptTokenCount`, which includes the cache read, `cachedContentTokenCount`, plus `toolUsePromptTokenCount`, which Google reports apart (as the GenAI registry's reference google-genai instrumentation counts it; the ledger's prompt tokens leave it out); output is `candidatesTokenCount` plus `thoughtsTokenCount`, and `gen_ai.usage.reasoning.output_tokens` is `thoughtsTokenCount` when reported; no cache write, which Gemini does not report |
| `gen_ai.conversation.id` | the session id, only when the client gave one: never one Prefixwise made up, and never a user id used as a session (Anthropic `metadata.user_id`, LiteLLM's `user`) |
| `gen_ai.conversation.compacted` | `true` when the client signalled a compaction |
| `prefixwise.cache.cause` | the miss cause (`none` for a hit; see the README's cause table) |
| `prefixwise.cache.legit` | `true` for an expected miss (first request, model switch), `false` for waste |
| `prefixwise.cache.detail` | the sub-reason, e.g. `ttl_shortened`, `lookback_exceeded` |
| `prefixwise.cache.avoidable_tokens`, `prefixwise.cache.avoidable_cost_usd`, `prefixwise.cost_usd` | |
| `prefixwise.cache.provider_reason`, `prefixwise.cache.evidence`, `prefixwise.cache.secondary_causes`, `prefixwise.fixes` | when present |
| `prefixwise.request_id`, `prefixwise.session_id`, `prefixwise.agent_id`, `prefixwise.task_id` | join keys to the ledger and `/api/v1` |
| `error.type`, span status ERROR | failed requests (no usage) |
| `prefixwise.recorded = false` | the call succeeded but Prefixwise could not classify it (not an error) |

Spans never carry prompt or completion text.

## Traces

Through the proxy, a request carrying a W3C `traceparent` header gets its span in the caller's
trace (OpenTelemetry-instrumented HTTP clients send it), and `traceparent` / `tracestate` are
passed on to the upstream, so a traced engine or gateway joins the same trace. With
`prefixwise.wrap`, the span is a child of whatever span is current when the call returns. The
LiteLLM callback runs on LiteLLM's logging thread, where your span is usually not current, so
its spans may start new traces.

The span covers the call: from when the proxy received the request (or, in process, when the
SDK call started) to when its response was recorded; a resend without a field an upstream
rejected stays within the one span. Exporting can never fail a request: an error is reported
once on stderr and ignored.

## Reading a trace file: `prefixwise inspect`

`prefixwise inspect PATH` reads one trace file you already have and says what is in it. It needs no proxy,
no key and no network, writes nothing, and prints only counts and its own words: never an id, a name, a model
or an attribute value from the file.

```bash
prefixwise inspect examples/trace.otlp.jsonl   # OTLP JSON: one {"resourceSpans": [...]} object, or one per line
prefixwise inspect rows.jsonl                  # a ledger as JSON Lines: prefixwise export, or a --sink file
prefixwise inspect rows.jsonl --json           # the same answer as data
```

```text
OpenTelemetry traces: 5 spans in 1 trace, 4 linked to a parent in this file

Calls (layer / operation, records, how it is known)
  app / execute_tool        1  inferred
  app / invoke_agent        1  inferred
  provider / chat           3  inferred
Links (a span to its direct children, by span id)
  app / invoke_agent -> app / execute_tool        1
  app / invoke_agent -> provider / chat           3
Layers not seen: sdk, gateway, engine, retrieval. Not seen in this file is not the same as absent.

Cache review: ABSTAIN
  There is not enough evidence to rank a cause or rule out avoidable tokens.
  Left out, a count or verdict is incomplete, malformed or contradictory: 1 request.
```

Here a span marks 3,000 tokens avoidable, but omits the cache-read count needed to check that amount.
The graph still includes the span. To read [OpenInference observations in Python](export-readers.md)
without importing cache verdicts, use the separate byte reader.

**The calls and how they connect.** Records are grouped by layer (`app`, `sdk`, `gateway`, `provider`, `engine`,
`retrieval`, or `unknown`) and operation, and each group says how it is known:

| How it is known | What stands behind it |
|---|---|
| `observed` | Prefixwise wrote the record. A ledger row's `edge` names where it was recorded: `prefixwise-wrap` is `sdk`, `prefixwise-proxy` and `import-gateway` are `gateway`. LiteLLM runs as an SDK or as a gateway and an ASGI app can be any server, so `litellm` and `prefixwise-asgi` name no layer. A `prefixwise.cache` span (`PREFIXWISE_OTEL=cause`) is one call's verdict and names no layer either. |
| `inferred` | Read from a span's standard attributes: `gen_ai.operation.name` of `chat`, `generate_content`, `text_completion` or `embeddings` is a call to a model API (`provider`), `invoke_agent` and `execute_tool` are `app`, `retrieval` is `retrieval`; a span of kind SERVER is a `request` to some server. It is the caller's span: it does not show which backend served the call. A ledger row is counted a second time this way, as the API its `api` column names. |
| `unknown` | Nothing read here says what the record is. A provider name alone says which API was called. It is never read as an SDK, a gateway or an engine. |

A link is a span's direct parent, found by trace id and span id, in any order and across batches. Nothing is
joined by time, name, model or session. A ledger row has no parent link, so a ledger shows calls and not how they
connect. A layer that is "not seen" is one this file does not show; `inspect` does not assign `engine`. Under "Gaps" it
lists what the file cannot show: parents that are not in the file, repeated ids, loops, a trace with more than one
root, rows without a request id, spans whose exporter dropped attributes.

**The cache review** is one of three, by what the file supports:

| Status | When | What it says |
|---|---|---|
| `review` | Ledger rows or spans mark tokens avoidable and include both input and cache-read counts supporting the amounts | Each such cause with its requests and tokens, most tokens first, in the report's words for the cause and the fix. The order says what to test first. It is not a saving, and no dollars are shown. |
| `observe` | Token counts without a verdict (another instrumentation's GenAI spans), or every request judged and nothing avoidable | Without verdicts: how many input tokens were not read from the cache. No cause and no fix is named, since first writes and new content are uncached too. |
| `abstain` | Neither | Why: no model call with a verdict or counts, every request the first of its conversation, requests that could not be weighed, or ids that cannot be trusted |

Only the innermost model-call spans are counted. An outer span can repeat the same tokens (an instrumented client
calling through the Prefixwise proxy), so this can omit distinct nested calls. Requests left
out are counted by why: failed, attributes dropped, a count or verdict of the wrong kind or counts that contradict
each other, no token counts, zero prompt tokens, no verdict, cause not determined. A count that is missing is not
read as zero. If a request id or span identity is missing or repeated, parent links loop or a trace has more
than one root, the review abstains, because a call could be counted twice or not at all. On spans,
`prefixwise.request_id` is optional, but when present must be nonempty and unique across the file. A cause without
its avoidable-token count is an incomplete verdict, not evidence of zero avoidable tokens.

A positive avoidable amount must fit within input minus cache reads **on the same record**. This checks
arithmetic, not the stated cause. If either count is missing, the review excludes that claim as `invalid`;
it does not assume zero reads or borrow a count from another span. This includes `cause` mode, which keeps
usage private, and GenAI spans with omitted zero reads. Use the ledger export for a review with measured
counts. An explicit zero avoidable amount needs no such bound, but a `model_switch` marked `legit=false`
is contradictory even when the amount is zero.

Usage-only requests and requests shed under load were not judged. Their counts can support observation only.
A zero stored in place of a missing cached count is excluded, as is a zero on a shed row where the file cannot
show whether it was measured. The count of uncached input covers only calls with both counts available.

**What it reads.** From a span: its ids, kind, status and dropped-attribute count, `gen_ai.operation.name`,
`gen_ai.usage.input_tokens`, `gen_ai.usage.cache_read.input_tokens`, Prefixwise's `prefixwise.cache.cause`, `.legit`
and `.avoidable_tokens`, and whether `gen_ai.provider.name` (or `gen_ai.system`), `prefixwise.provider` and
`error.type` are there. From a ledger row: `cause`, `legit`, `prompt_tokens`,
`cached_tokens`, `avoidable_tokens`, `status`, `error`, `request_id`, `edge`, `api`, `org` and `schema_version`.
It checks `detail` and `evidence` (on spans, `prefixwise.cache.detail` and `.evidence`) for markers of unjudged
calls and missing counts. The JSON parser reads the whole file, but message text and names are not used or printed.

**What it refuses** (exit 2, one line on stderr; any answer, an abstention included, is exit 0):

- a file that is not UTF-8 JSON, has a repeated key in an object or a number that is not finite, mixes ledger rows
  with OTLP documents, or holds something that is neither (a CSV export, OTLP protobuf, a ledger's SQLite file:
  read that one with `prefixwise report --ledger`);
- trace and span ids that are not hex, as OTLP JSON writes them, or all zeros; a span that repeats an attribute key;
- a ledger row written by a newer Prefixwise (a higher `schema_version`);
- inconsistent organization labels (`org`, `prefixwise.org`, `tenant.id`, `org.id`, `organization.id`). Supply a
  single trusted export: every row or span must carry the same labels, including which are missing. Spans inherit
  labels from their resource. A file without labels is treated as one scope; the command cannot verify its origin;
- more than 8 MiB or 20,000 rows or spans, since the file is read whole. `--max-bytes` and `--max-records` raise
  either limit.

`--json` gives `{"source": "ledger" | "otlp", "graph": {...}, "review": {...}}`. `graph` has `records`, `traces`,
`linked`, `nodes` (`layer`, `operation`, `evidence`, `count`), `edges` (`from` and `to` are positions in `nodes`,
with a `count`), `layers_seen`, `layers_not_seen` and `gaps`. `review` has `status`, `requests` (how many were
read, how many had a verdict, and how many were left out, by why), `findings` and `notes`. Each finding carries
`support` (`review` or `observe`), so a consumer can tell a cause Prefixwise named from a bare count. From Python:
`prefixwise.trace_file.inspect_file(path)` returns the same dict and raises `TraceFileError` for a file it refuses.

## Application map (Python v1)

Use `application_map(raw: bytes) -> ApplicationMap` to see individual spans and their direct parents rather
than `inspect`'s grouped graph. Supply one trusted, single-scope OTLP JSON or JSON Lines export in memory.
The same organization checks and default limits as `inspect` apply; invalid input, including a ledger, raises
`prefixwise.trace_file.TraceFileError`. No files, services or devices are queried.

```python
import json
from prefixwise.application_map import application_map

call = {"traceId": "1" * 32, "spanId": "2" * 16, "attributes": [
    {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
    {"key": "gen_ai.request.max_tokens", "value": {"intValue": "512"}},
]}
export = {"resourceSpans": [{"scopeSpans": [{"spans": [call]}]}]}
result = application_map(json.dumps(export).encode())
assert result["nodes"][0]["max_tokens"] == 512
assert result["layers"]["model"] == ["span 1"]
assert result["layers"]["engine"] is None  # unknown, not evidence of no engine
```

The JSON result has `version: "v1"`, `nodes`, `layers` and `gaps`. `null` means unknown or not applicable.

- `nodes` has one entry per span in export order, including failures and disconnected spans. `alias` and
  `parent` are local span aliases; a null parent means root **or** unjoined. `gaps` counts `inspect`'s gaps
  by code, including missing parents, duplicate IDs and dropped attributes. Links are not network routes,
  and nested spans can describe the same call. `duration_ns` is elapsed span time from valid clocks.
- `operation` is a recognized `gen_ai.operation.name`. `layers` indexes span aliases by `model` (chat,
  generate_content, text_completion, embeddings), `tool` (execute_tool), `retrieval`, `provider`, `gateway`,
  `engine` and `accelerator`. A span can occur in several lists. `provider` uses only known API names such as
  `openai` from `gen_ai.provider.name` or legacy `gen_ai.system`; conflicting values are unknown. This does
  not identify the serving backend.
- To identify infrastructure, your instrumentation can set a **span** string attribute `prefixwise.layer`
  to exactly `gateway`, `engine` or `accelerator`. This optional map convention is not an automatic detection
  or an attribute emitted by the standard Prefixwise exporter. Names, endpoints and metrics never establish it.
- `model` and `tool` are aliases for equal request model and tool names within this result only. On generation
  spans `max_tokens` reads `gen_ai.request.max_tokens` (positive 32-bit signed integer, canonical decimal or
  JSON integer in `intValue`); `stream` reads only an explicit `gen_ai.request.stream` boolean. These are
  request settings, not output counts or evidence that an option took effect.

## Diagnose a trace file

`prefixwise diagnose run.json` (or `prefixwise diagnose --file run.json`) adds [execution and latency](#execution-and-latency)
and [agent findings](#agent-findings) to the cache review. Pass a finished OTLP JSON file or ledger JSON Lines
export, not a link. The limits are 8 MiB and 20,000 rows or spans. Nothing is registered or written.
The report says `file` instead of the path (`"app": "file"` in `--json`). `PREFIXWISE_REGISTRY` is ignored;
use `--app` and `--registry` only for named exports. In Python, `prefixwise.registry.diagnose_file(path)`
returns the same dict as `--json`. Over HTTP, `prefixwise serve` gives the same report for a trace sent in
the request ([`POST /api/v1/diagnose`](API.md#post-apiv1diagnose), `Client.diagnose_trace`) and for a named
export ([`GET /api/v1/apps/{app}/diagnose`](API.md#get-apiv1appsappdiagnose), `Client.diagnose`), without tool names.

## Save a structural copy

For a **single scope** of OTLP JSON or Prefixwise ledger JSON Lines, filter the export in memory before
saving it. `filter_bytes` returns new bytes in the same format or raises `TraceFileError` without quoting
input values. It does not open files, send data or retain a copy for later use.

```python
from prefixwise.trace_filter import filter_bytes

structural_export = filter_bytes(export_bytes)  # save only the result, not export_bytes
```

For a file you already have, `prefixwise filter-trace PATH --registry DIR --app NEW` registers only the
finished structural copy. Both options are required. The source file remains unchanged. This does not
change proxy, collector, `export --register` or upstream storage behavior. Try the synthetic example:

```sh
work=$(mktemp -d)
mkdir -m 700 "$work/registry"
python examples/agent_trace.py > "$work/source.jsonl"
prefixwise filter-trace "$work/source.jsonl" --registry "$work/registry" --app sample
prefixwise diagnose --registry "$work/registry" --app sample
```

The six failed tool calls still occupy 180 of 399 seconds. Their name is gone, even with `--show-tool-names`.

- OTLP keeps local trace, span and parent links, recognized operations, failure status, dropped-attribute
  counts, durations, relative start and valid reply offsets, recognized token counts and normalized cache
  verdicts. A `PREFIXWISE_OTEL=cause` call without a verdict keeps an empty `prefixwise.provider`
  attribute to mark the call type, not a provider name or an invented verdict. Each trace starts at
  **1 ns**, not wall time. Tools are numbered within each trace.
- Ledger rows keep local request numbers, known edge and API categories, status, failure, positive measured
  latency, token counts and normalized verdicts. Missing counts stay absent or `null`; measured zeroes stay zero.
- Both formats omit personal labels, original identifiers, names, models, hashes, messages, tool arguments
  and results, events and other unlisted fields. This loses provider-only labels, exact-input comparisons,
  prices, secondary causes, embedding grades, CPU and generation timings. Do not merge, replay or re-ingest
  the copy. **Not anonymous:** counts, timing and call patterns can identify a run or encode sensitive values.
- The [reader limits](#reading-a-trace-file-prefixwise-inspect) apply to input and output (8 MiB and 20,000
  records each). Inconsistent scope labels, ambiguous identities, contradictory verdicts, invalid
  core counts and malformed span clocks are refused. Unlabelled tenant boundaries cannot be detected.
  Use trusted local directories and a new non-sensitive name. The [registry rules](#named-exports) apply:
  private app directory (0700), owner-only file (0600), no replacement. Protect the copy too.

**What survives diagnosis?** In the [paired synthetic tests](../tests/test_trace_filter.py), `diagnose`
reported failures in 4/4 failure cases before and after, and made no alerts on eight healthy cases,
including four permitted repeat calls. The failed record positions also matched. `diagnose` did not flag
wrong amounts in either view. A separate test-only check found 4/4 wrong amounts from the original tool
arguments and had to abstain on all four copies. A matching-input finding also disappeared when its hashes
were removed. Ledger cache reviews matched on both a planted miss and a healthy row; pricing and generation
measurements disappeared. These are constructed examples, not estimates of accuracy or privacy.

## Named exports

To review the same workload more than once, give its export a name. An app here is **one saved file**,
not an installed program. The five commands from `discover` through `diagnose` only read local data. They never import the app, replay
requests, call a model or change the export. For a one-off file use [diagnose](#diagnose-a-trace-file) or [inspect](#reading-a-trace-file-prefixwise-inspect).

Try it with a synthetic ledger in a fresh directory:

```sh
prefixwise demo --pause 0 --keep demo
export PREFIXWISE_REGISTRY="$PWD/exports"
mkdir -m 700 "$PREFIXWISE_REGISTRY"
prefixwise export --ledger demo/before.db --register checkout

prefixwise discover                          # registered names, sorted; no trace contents read
prefixwise describe --app checkout           # source, visible layers and operations, verdict coverage
prefixwise doctor --app checkout             # is there evidence to review? what is missing?
prefixwise observe --app checkout            # measured baseline, no recommendations
prefixwise diagnose --app checkout           # what to test and why; add --verbose for the graph
prefixwise observe --app checkout --json
```

`export --register` reads the **explicit** `--ledger` file read-only. Use a trusted, current Prefixwise
ledger. It saves the same sensitive metadata (including IDs) as an ordinary JSONL export, not a live
connection. Protect the snapshot and reports. Select a single organization with `--where org=shop` or
narrow the window with `--since 24h`. Empty, mixed-organization or oversized exports are refused.
The registry must already exist. Each snapshot needs a **new** name: registration creates a private
app directory (0700) and `trace.jsonl` (0600), never replacing a file or directory. It needs a local
filesystem supporting hard links for publication. Don't combine it with CSV, `--baseline` or `-o`.

`--registry DIR` overrides `PREFIXWISE_REGISTRY`. There is no default search. Choose a dedicated local
directory you control, with at most 256 entries. Each `<app>` is a directory named `[a-z][a-z0-9-]{0,62}`
containing only `trace.jsonl`: a finished ledger export (not `export --baseline`) or OTLP JSON as above,
at most 8 MiB and 20,000 rows or spans. Use regular files, not links. `discover` skips names or layouts
that don't match; `doctor` reads and validates the named file. Requires directory-relative, no-follow opens
(as on Linux and macOS). Don't put secrets in app names: they are printed. Protect exports as you would
the ledger or traces; by default the reports don't print request ids, models, tool names or free text from them.

- `observe` and `diagnose` both show [operations, execution and latency](#execution-and-latency).
  `observe` makes no recommendations. Its **token totals** include only calls with both positive input
  tokens and a known cached count, including a measured zero. With none, totals are unknown (`null`),
  not zero.
  `requests.read` counts model calls considered, `requests.judged` those with verdicts; neither is
  necessarily `usage.measured`. The same exclusions, identity checks and innermost-span rule as `inspect`
  apply. The graph still counts records, including outer spans.
- `diagnose` separately uses the `inspect` cache review. **Review** ranks recorded avoidable causes by tokens, not savings.
  **Observe** can mean counts without a verdict: uncached input includes new content. **Abstain** means
  the evidence cannot support a conclusion. For the underlying ledger, `prefixwise report --ledger demo/before.db`
  shows the decision and cost, `prefixwise fixes --ledger demo/before.db` ranks possible changes, and
  `prefixwise explain --diff a.json b.json` compares two request bodies you supply separately.
- All five accept `--verbose` for detail or `--json` for data, not both. Exit 0 includes an empty discovery
  and an abstention. Invalid arguments, bad registrations and unreadable or malformed files exit 2 with a
  diagnostic on stderr, not partial JSON.

In Python, `prefixwise.registry.discover(directory)` returns the list in `discover --json`'s `apps`.
`prefixwise.registry.app_report(directory, "checkout", view="observe")` returns the same dict as the CLI
(`describe`, `doctor`, `observe` or `diagnose`). Each includes `app`, `source` and `graph`. `observe` adds
`requests` and `usage` (`measured`, `prompt_tokens`, `cached_tokens`, `uncached_tokens`); `diagnose` adds
`review` as in `inspect` and a separate list of execution `findings` (`what`, `next`). Both include
`workload`, `execution`, `latency` and [observations](#recorded-observations). Catch `prefixwise.trace_file.TraceFileError` for bad inputs.

For an in-memory export, `loaded = prefixwise.trace_file.load_bytes(raw)` takes `bytes` with the same
8 MiB and 20,000-record limits. Like `load(path)`, it returns `source`, `records` in file order, a `traces`
count and `gaps`. A record's `parent` is a zero-based index into `records`, or `None` for a root or an
unjoined record. Check `gaps` before interpreting links. There are no raw ids, free text or timestamps by default. See [agent findings](#agent-findings) for tool identifiers.
Pass `loaded` to `prefixwise.trace_file.graph` and `prefixwise.trace_file.review` for the `inspect` views.

For a separate [GPU snapshot](accelerator.md), pass `--gpu-csv gpu.csv` or `gpu_csv="gpu.csv"`
with `observe` or `diagnose`. Only then does the report include a top-level `accelerator` object.
Keep this file outside the registry. Samples are not joined to the trace and cannot confirm an
eviction. Routing and eviction findings repeat verdict labels, which may be inferred; check the
original ledger report or engine events for confirmation.

### Recorded observations

`observe` and `diagnose` include an `observations` object. A missing entry means no usable evidence,
not zero. Ambiguous identities, broken parent links or cycles suppress the whole object’s contents.
None changes the cache review. `diagnose` can suggest a check based on paired timings or matching inputs.

- [`generation`](generation.md): how long until the first chunk or token, and how long to decode?
  First bytes, chunks and tokens are not interchangeable. Only compare phases on calls reporting both.
- [`repeated`](repeated.md): how many marked calls have the same full input and scope? This requires
  explicit tags from the caller. It does not count shared prefixes or establish that reuse is safe.

- `embedding_grades`: `true` counts explicit `prefixwise.correct` boolean grades marked true;
  `graded` includes false as well. `records` counts all embedding spans, even repeated observations.
  Grades on failed spans or spans with dropped attributes are excluded. These are reported grades,
  not independent checks, unique requests or task outcomes.
- `process_cpu_ns`: set this custom [OTLP attribute](https://github.com/open-telemetry/opentelemetry-proto/blob/main/opentelemetry/proto/common/v1/common.proto)
  on a root `SERVER` span only. Supply the **difference** in process CPU time across the span, all
  threads included (`intValue`, 0 through 2⁶³−1 nanoseconds), not a cumulative clock reading. `samples`
  counts valid measurements on nonfailed roots without dropped attributes, `server_roots` all server
  roots. `p50`, `p95` and `p99` use the nearest ranks below. Windows may overlap or include unrelated
  work, so times are not added. CPU time can exceed elapsed time and says nothing about utilization or GPU time.
- `retry_replay`: `flagged` counts each [verdict](ALGORITHM.md) naming this cause once, whether primary
  or secondary, out of `judged` cache-review calls. This is not a count of attempts or repeated inputs.
- `pricing`: `priced` counts nonnegative ledger `cost` or OTLP `prefixwise.cost_usd` (`doubleValue`),
  including zero, out of `eligible` cache-review calls. Both pricing and retry counts use the same
  exclusions and innermost calls as `inspect`. No prices are inferred; for amounts see `prefixwise report`.

### Separate observations in one request (Python)

To see which steps failed and which exceeded **your** duration limits in the same trace, pass the
result of `trace_file.load` or `load_bytes` to `step_observations.report`. For example, with the
synthetic export from `python examples/agent_trace.py > run.json`:

```python
import json
from prefixwise import step_observations, trace_file

loaded = trace_file.load("run.json")
result = step_observations.report(loaded, latency_limits_ns={"chat": 100_000_000_000})
print(json.dumps(result, indent=2))
```

This returns six `failure` observations (steps 2–7) and one `latency_over_limit` (step 8, 129 s).
The first chat took 90 s, within the example limit. Step numbers index `loaded["records"]` from zero
in **export order**, not clock order. For example, the last observation is:

```json
{"step": 8, "parent_step": 0, "operation": "chat", "kind": "latency_over_limit",
 "start_ns": 270000000000, "duration_ns": 129000000000}
```

- `latency_limits_ns` echoes the supplied limits. Use `request`, `invoke_agent`, `execute_tool`,
  `retrieval`, `chat`, `generate_content`, `text_completion`, `embeddings` or `cache`, with nonnegative
  integer nanoseconds below 2⁶⁴ (`ValueError` otherwise). `{}` checks only failures. A nonfailed span must
  strictly exceed its operation's limit and have no dropped attributes. An explicit failure is still
  reported without timing and is never also flagged for latency. `latency` retains the [execution
  report's](#execution-and-latency) file-wide coverage, even when the request cannot be identified.
- `observations` keeps spans separate, even with matching names or nested calls. `parent_step` is the
  direct parent or `null` at `root_step`. `start_ns` is relative to the root. Within `root_ns`,
  `occupied_ns` counts time covered by at least one flagged span, `shared_ns` the subset covered by
  at least two. For example, intervals [3, 8) and [6, 22) seconds cover 19 seconds, sharing 2.
  Even a three-way overlap counts once. Don't add durations or infer independent failures, server
  concurrency, a cause or removable time.
- Read `unknowns` before interpreting an empty list. A `null` step means the report can't isolate one
  trace: `flat_ledger`, `multiple_traces` or a loader identity or parent-link gap. No observations or
  root times are assigned then. Step-specific reasons are `dropped_attributes`, `unknown_operation`,
  `missing_timing`, `invalid_timing` or `unplaced_interval` (zero length or not placed within its
  parent). Without complete, positive, contained timings, root and overlap measurements and all starts
  are `null`; usable individual durations remain. No signal means only that none met these checks.

### Agent findings

`diagnose` checks OTLP spans before presenting the workload and the independent cache review. Try the
[offline example](../README.md#diagnose-a-slow-agent-run-offline). An abstention on cache
causes doesn't rule out a tool failure. In `--json`, look in the top-level `findings`, not `review.findings`.
Each of these checks adds a `kind` alongside `what` and `next`:

- `failure`: failed spans out of all recorded spans for an operation. With one linked root and complete,
  positive timings inside each parent, `occupied_ns` counts the union of failed intervals for that operation.
  Overlapping failures count once. Otherwise occupancy is unknown (`null`), not zero. This is why failed
  tools can occupy 180 seconds of a 399-second run while contributing no successful latency samples.
- `repeated_tool`: at least three consecutive calls with the same `gen_ai.tool.name` among one parent's
  direct children. All siblings must have reliable, non-overlapping timings. An intervening model call
  breaks the sequence. If several runs qualify, the report shows the longest by occupied time and counts
  the runs. Matching names don't prove matching arguments or a retry loop.
- `output_concentration`: one call accounts for at least 80% of at least 1,000 measured output tokens
  across two or more innermost model calls with `gen_ai.usage.output_tokens`. Look at `measured` and
  `unknown` before generalizing. Missing counts aren't zero; a long response can be the requested result.

Findings with measured durations appear longest first, with failures first on ties. Failures whose occupancy
is unknown are called out separately from that comparison, not counted as zero. These cutoffs are prompts
for review, not performance targets. Findings can describe the same time:
**don't add their durations or treat them as recoverable latency**. Neither the trace nor a failure count
establishes what would have happened without those calls.

By default the report uses per-export aliases like `tool 1`. Only `diagnose --show-tool-names` asks to
print tool identifiers in findings, including JSON. Names must start with an ASCII letter or underscore
and contain only ASCII letters, digits, underscores and hyphens (64 characters maximum). Other names
keep their aliases. Even a simple name can be sensitive; review the export before opting in or sharing.
Python callers can set `show_tool_names=True` on `app_report(..., view="diagnose")`, or on `load` and
`load_bytes` when preparing records for `execution.analyze(loaded, include_agent_findings=True)`.

### Execution and latency

An embedding trace can say something useful even when **Cache review: ABSTAIN**. Suppose three parents
have two `embeddings` children each. All six spans have durations, and the second child starts at or after the
first finishes in each pair. `diagnose` reports three groups without overlap and
suggests testing batching **if** the inputs are independent. Compare correctness and end-to-end latency
on the same work. The file does not show whether a later call needed an earlier result, whether clocks
were aligned across systems, or whether all spans were exported. Overlap describes the recorded timeline,
not server concurrency, hardware utilization, wasted time or a speedup.

- **Workload.** `workload.operations` counts each record once by operation (ledger API or `unknown` for
  ledger rows). `model_calls` counts ledger rows or model operation spans, including `embeddings`. Nested
  spans may describe one request. The cache review still uses the narrower [rules above](#reading-a-trace-file-prefixwise-inspect):
  no embedding spans, no double counting outer model spans.
- **Latency.** Each entry in `latency.operations` counts `samples`, `missing`, `invalid` and `failed`
  separately. Failed records are excluded first. [OTLP span](https://github.com/open-telemetry/opentelemetry-proto/blob/main/opentelemetry/proto/trace/v1/trace.proto)
  duration is `endTimeUnixNano - startTimeUnixNano`
  using positive integer timestamps (or canonical decimal strings). Equal timestamps measure zero;
  a reversed or incomplete pair is invalid. Ledger `latency_ms` is upstream time, rounded to nanoseconds;
  zero can mean unmeasured. Percentiles (`p50`, `p95`, `p99`) use the nearest rank, one duration per
  timed record, not per user or session. No samples means `null`. JSON uses ns; text uses readable units from nanoseconds to minutes.
- **Execution.** `widths` counts parents by number of linked direct children. Two or more form one
  sibling group. Comparisons require positive, contained intervals, no failed members or dropped
  attributes (parent included), and no missing or ambiguous links in the file. Otherwise the group
  is unknown. Touching intervals do not overlap. `serial_groups` have no overlap, `overlap_groups`
  form one connected set of overlapping intervals, and `mixed_groups` have both overlapping and
  separate intervals. `peak_siblings` is the largest number of intervals active together; `union_ns`
  reports percentiles of time covered by at least one child per comparable group. `by_operation` splits
  these measurements by child operation, with unlike siblings under `mixed`. The timing of mixed
  operations or a single comparable group of tools is descriptive, not a finding on its own. Explicit
  failures and repeated tools are still checked separately.

`prefixwise.execution.analyze(loaded)` returns the three sections and `findings` without reading a file.
The loader returns `duration_ns` and `timing_invalid` per record, and `siblings_start_ns` relative to a
containing direct parent. Two optional OTLP attributes are specific to Prefixwise, not standard GenAI
attributes. `prefixwise.correct` (boolean) is a reported outcome on a nonfailed embedding span, not
independent verification. `prefixwise.reply_ns` (integer) means time from a common ready point at parent
start until this child's reply. It must be at or after the child's end and within the parent.

`execution.reply_exposure` is `null` without eligible groups. It uses only comparable serial groups of
the same known operation with every reply recorded by the next child's start. `overlap_ns` weights each
child duration by the number of replies still outstanding, including its own; `reply_ns` sums the reply
offsets. Both are in request-nanoseconds, **not** elapsed time. `groups` and `requests` give the coverage.
The percentage shown for each operation is `overlap_ns / reply_ns` for those groups only. For example,
if two children run from 0–2 and 4–8 ms and reply at 2 and 8 ms, their spans overlap 2 × 2 + 4 = 8
of 2 + 8 = 10 request-ms of waiting (80%). That does not mean 80% could be saved.
