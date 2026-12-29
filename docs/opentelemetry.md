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

Cache review: REVIEW
  1. the same tools were sent in a different order or format (1 request, 3,000 tokens marked avoidable)
     To test: Send the same tools in the same order, written the same way, on every request.
  Listed by the tokens the verdicts in this file mark avoidable. The order says what to test first, not what a fix would save.
  This covers prompt caching. It says nothing about waiting time or whether the tasks came out right.
```

**The calls and how they connect.** Records are grouped by layer (`app`, `sdk`, `gateway`, `provider`, `engine`,
`retrieval`, or `unknown`) and operation, and each group says how it is known:

| How it is known | What stands behind it |
|---|---|
| `observed` | Prefixwise wrote the record. A ledger row's `edge` names where it was recorded: `prefixwise-wrap` is `sdk`, `prefixwise-proxy` and `import-gateway` are `gateway`. LiteLLM runs as an SDK or as a gateway and an ASGI app can be any server, so `litellm` and `prefixwise-asgi` name no layer. A `prefixwise.cache` span (`PREFIXWISE_OTEL=cause`) is one call's verdict and names no layer either. |
| `inferred` | Read from a span's standard attributes: `gen_ai.operation.name` of `chat`, `generate_content`, `text_completion` or `embeddings` is a call to a model API (`provider`), `invoke_agent` and `execute_tool` are `app`, `retrieval` is `retrieval`; a span of kind SERVER is a `request` to some server. It is the caller's span: it does not show which backend served the call. A ledger row is counted a second time this way, as the API its `api` column names. |
| `unknown` | Nothing read here says what the record is. A provider name alone says which API was called. It is never read as an SDK, a gateway or an engine. |

A link is a span's direct parent, found by trace id and span id, in any order and across batches. Nothing is
joined by time, name, model or session. A ledger row has no parent link, so a ledger shows calls and not how they
connect. A layer that is "not seen" is one this file does not show; today no file shows `engine`. Under "Gaps" it
lists what the file cannot show: parents that are not in the file, repeated ids, loops, a trace with more than one
root, rows without a request id, spans whose exporter dropped attributes.

**The cache review** is one of three, by what the file supports:

| Status | When | What it says |
|---|---|---|
| `review` | The file holds Prefixwise verdicts that mark tokens avoidable: ledger rows, or spans Prefixwise exported in either mode | Each such cause with its requests and tokens, most tokens first, in the report's words for the cause and the fix. The order says what to test first. It is not a saving, and no dollars are shown. |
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

## Named exports

To review the same workload more than once, give its export a name. An app here is **one saved file**,
not an installed program. The five commands from `discover` through `diagnose` only read local data. They never import the app, replay
requests, call a model or change the export. For a one-off file use [inspect](#reading-a-trace-file-prefixwise-inspect).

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
prefixwise diagnose --app checkout --verbose # call graph, causes, affected requests, what to test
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
the ledger or traces; the reports don't print request ids, models or free text from them.

- `observe` counts only calls with **both** positive input tokens and a known cached count, including a
  measured zero. The totals cover those calls only. With none, totals are unknown (`null`), not zero.
  `requests.read` counts model calls considered, `requests.judged` those with verdicts; neither is
  necessarily `usage.measured`. The same exclusions, identity checks and innermost-span rule as `inspect`
  apply. The graph still counts records, including outer spans.
- `diagnose` uses the `inspect` review. **Review** ranks recorded avoidable causes by tokens, not savings.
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
`review` as in `inspect`. Catch `prefixwise.trace_file.TraceFileError` for bad inputs.

For an in-memory export, `loaded = prefixwise.trace_file.load_bytes(raw)` takes `bytes` with the same
8 MiB and 20,000-record limits. Like `load(path)`, it returns `source`, `records` in file order, a `traces`
count and `gaps`. A record's `parent` is a zero-based index into `records`, or `None` for a root or an
unjoined record. Check `gaps` before interpreting links. There are no raw ids, free text or timestamps.
Pass `loaded` to `prefixwise.trace_file.graph` and `prefixwise.trace_file.review` for the `inspect` views.
