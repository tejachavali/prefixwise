# Prefixwise architecture

How Prefixwise is built today (`main` after 0.20.1, January 2027): the parts, how a request flows through
them, where data lives, and the rules every part keeps. For why it was designed this way, the
original research is in [DESIGN.md](DESIGN.md) (kept as written); the detailed designs are
[DATA.md](DATA.md) (data and metrics), [API.md](API.md), [ENGINES.md](ENGINES.md) (vLLM and
SGLang), [opentelemetry.md](opentelemetry.md) and [prometheus.md](prometheus.md).

## What it does, in one paragraph

Every LLM request an agent sends either reuses the provider's prompt cache or pays to recompute
its prefix. Prefixwise looks at each request and its response, names the **one** reason the
cache missed (19 causes, plus a sub-reason where the evidence allows), says whether that miss
was waste or expected, prices it, and records it in a local SQLite ledger. `prefixwise report`,
the HTTP API and `prefixwise export` read that ledger; Prometheus counters and OpenTelemetry
spans are emitted live, as each request is recorded. It stores hashes and counts, never prompt
text (the edge holds one thing in memory: an Anthropic message thread's conversation, for at most an
hour after its last use, never in the ledger or a record; see "No prompt text" below). It is an edge (where the request is) and a collector (where the ledger is), one process
or many.

## The shape of it

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/architecture-dark.svg">
  <img alt="How a request flows through Prefixwise: four ways in (the proxy, prefixwise.wrap, LiteLLM, agent logs); an edge reads, forwards and fingerprints the request where it is and joins the engine's KV-cache events; a turn record of hashes and counts crosses to a collector, in one process or over HTTP or a Redis Stream partitioned by session, which names one cause and writes one SQLite ledger row; six ways out (Prometheus from the collector, OpenTelemetry from the edge, report, API, export, sinks)" src="figures/architecture-light.svg">
</picture>

The chart shows the proxy, `prefixwise.wrap`, LiteLLM and agent logs. Four more ways in are not drawn there:

- the vLLM/ASGI middleware;
- a gateway's request log (`prefixwise import gateway`), replayed through the proxy's own pipeline;
- a gateway's copies of its calls, sent after each response to the copy intake (`POST /api/v1/copies` on
  `prefixwise collect`) and judged live through the same replay;
- `prefixwise explain`, which runs the same classifier offline on saved requests.

Prefixwise is two halves with one boundary: an **edge**, where the request is, and a
**collector**, where the ledger is. The same, with every module named, as a Mermaid diagram:

```mermaid
flowchart LR
  subgraph IN[Ways in]
    P["Proxy<br/>prefixwise serve / run"]
    W["prefixwise.wrap<br/>(Anthropic / OpenAI SDKs, boto3 Bedrock)"]
    MW["asgi.py<br/>middleware in vLLM / Starlette"]
    L["LiteLLM callback"]
    I["Log import<br/>Claude Code, Codex"]
    G["import gateway<br/>gateway_import.py"]
    CI["copy intake<br/>intake.py, on collect"]
    X["prefixwise explain<br/>(offline)"]
  end
  subgraph edge[Edge: proxy.py, sdk.py]
    PR["prepare / finalize"]
    F["fingerprint.py<br/>block hashes"]
    E["engines.py<br/>vLLM / SGLang KV events"]
    N["diagnostics.py<br/>ask the provider for its reason"]
    REC["records.py<br/>TurnRecord: hashes, counts, usage, verdicts"]
  end
  subgraph wire[One process, or a wire]
    T["transport.py<br/>HTTP to prefixwise collect"]
    LOG["log.py<br/>Redis Stream, partitioned by session"]
  end
  subgraph coll[Collector: collector.py]
    C["classifier.py<br/>one cause"]
    D["details.py<br/>sub-reason"]
    SC["diagnostics.py<br/>agreement with the provider"]
    PZ["pricing.py<br/>dated prices"]
  end
  LED[("ledger.py<br/>SQLite")]
  SK["sinks.py<br/>JSONL, ClickHouse"]
  subgraph OUT[Ways out]
    R["prefixwise report<br/>findings.py"]
    A["HTTP API /api/v1<br/>api.py"]
    M["metrics.py<br/>(every number)"]
    PM["Prometheus /metrics<br/>prom.py"]
    OT["OpenTelemetry spans<br/>otel.py"]
    EX["prefixwise export"]
  end
  P --> PR
  W -->|Recorder| PR
  MW --> PR
  G -->|replayed on the log's clock| PR
  CI -->|replayed on the copies' clock| PR
  L -->|Recorder| PR
  I --> LED
  X --> C
  PR --> F --> REC
  E --> REC
  N --> REC
  REC -->|in process| C
  REC -.-> T -.-> C
  REC -.-> LOG -.-> C
  C --> SC
  C --> D --> PZ --> LED
  LED --> SK
  C -. each row .-> PM
  PR -. each row .-> OT
  LED --> M --> R
  M --> A
  M --> EX
```

- **The edge** is wherever the request is. **The proxy** (`proxy.py`, stdlib only) is the reference
  edge: an OpenAI- and Anthropic-compatible HTTP server (with Gemini's, Google Cloud's and Azure's own
  paths when the upstream is theirs) that forwards to the real provider (or a vLLM / SGLang server) and sees the exact bytes sent and received. **`prefixwise.wrap` and the
  LiteLLM callback** do not forward anything: the call already happened. They hand the request and
  response to `sdk.Recorder`, which runs the proxy's own `prepare` / `finalize` in mock mode with no
  fixes, so they build the same record. An edge asks the provider for its own miss reason
  (`diagnostics.py`, chained to the conversation's previous response id) and, for a self-hosted
  engine, joins the request with its KV-cache events (`engines.py`); both verdicts ride in the
  record. It keeps what a request needs on its way out (requests in flight by prefix, streams not
  yet recorded, fields an upstream rejected, and the conversation of each Anthropic message thread,
  prompt text held in memory only, never in a record, so a continue request is judged as the
  conversation it stands for) and, with a remote collector, each conversation's
  last response id for that chain. OpenTelemetry spans are exported here, where the request's
  trace is; with a remote collector they carry no verdict.
- **The turn record** (`records.py`) is the boundary: block hashes, positions, counts, digests of the
  prompt-affecting parameters, the provider's usage, the engine join's verdict, and a large system or
  tool block's segment digests (keyed with a salt that never leaves the edge's process), and what the
  conversation waited on (a label, or a tool's name). A system block also carries `first_at`, three
  numbers for where its first volatile value, first date and first id sit (`docs/ALGORITHM.md`), nothing
  of the text.
  It is versioned, and a collector refuses a version it does not read; a field added later rides
  inside one an older collector already reads (`UNSPACED_TAG`, `SEGMENTS_TAG`, `INSTRUCTIONS_TAG`,
  `WAITED_TAG`, `WAIT_TOOL_TAG`, `FIRST_AT_TAG` in a block's volatile kinds), so an edge can be upgraded before its collector.
- **The collector** (`collector.py`) owns the conversation state (lanes per session and model,
  Responses snapshots, per-session facts), compares each record with its conversation's previous
  turn, names the cause, scores it against the provider's reason, prices it and writes the ledger;
  one lock serializes `ingest`, which is the ordering a conversation needs. Prometheus counters are
  fed by its rows. In one process the edge calls it directly. In a fleet, records
  cross **HTTP** (`transport.py`, `prefixwise collect`: one collector, one ledger) or a **Redis
  Stream partitioned by session** (`log.py`, `prefixwise collect --log --partitions`: several
  collectors, each owning its partitions, replaying its state after a restart, acknowledging a
  record only after its row is written).
- **Log import** (`importers.py`) reads Claude Code and Codex session logs for subscribers a
  proxy cannot reach. Logs have usage but no prompts, so it names only what the log shows
  changed (model, compaction, upgrade, a changed system prompt, effort, expiry) and leaves the
  rest `unknown`. It writes the same ledger rows, to its own ledger file.
- **Gateway log import** (`gateway_import.py`) is different: a gateway's log has the request bodies, so
  its lines are replayed through the proxy's own `prepare` / `finalize` on the log's clock and get the
  verdicts the live proxy would have given, in a ledger file of their own. Both go through
  `gateway_import.Replay`, which takes each call's start, first-byte and end events in the order of their own
  times and sets the pipeline proxy's clock (`PrefixwiseProxy.clock`) to them.
- **The copy intake** (`intake.py`, `POST /api/v1/copies` on `prefixwise collect`) is the same replay, live: a
  gateway in another language sends a copy of each call (the log line's shape) after its response, in the
  background; the collector answers 202 at once, holds each copy a short window (2 s) so copies of concurrent
  calls are taken in the order of their own times, and writes the rows to its own ledger. Bounded: copies past
  its limits are dropped and counted (`/health`).
- **Sinks** (`sinks.py`) get a copy of every committed row (JSONL, ClickHouse), never on the ledger's
  write path.
- **`prefixwise explain`** (`explain.py`) runs the fingerprinting and classifier on saved
  request bodies, with no proxy and no API key.
- **`prefixwise inspect`** (`trace_file.py`) reads one file back, offline and read-only: a ledger as JSON
  Lines (`prefixwise export`, the JSONL sink) or OTLP JSON traces. It joins spans by their parent ids, and
  reviews cache misses only from the verdicts already in the file: it classifies nothing itself.

## A request through the proxy

```mermaid
sequenceDiagram
  participant A as Agent
  participant P as Prefixwise proxy
  participant U as Upstream (provider / vLLM / SGLang)
  participant K as KV-event stream(s)
  A->>P: POST /v1/messages (or /chat/completions, /responses)
  Note over P: prepare(): identity, strip Prefixwise fields,<br/>chain diagnostics, optional fixes, facts
  P->>U: forward (client's auth passed through)
  U-->>P: 400/422 naming a field Prefixwise added?
  Note over P: resend exactly as the client sent it
  U->>P: response (or SSE stream, relayed as it arrives)
  K-->>P: blocks stored / removed (engine join only)
  Note over P: finalize(): fingerprint, engine verdict,<br/>classify, sub-reason, price, ledger row,<br/>Prometheus, OpenTelemetry span<br/>(streams: when the stream ends)
  P->>A: upstream response unchanged + X-Prefixwise-* headers
```

1. **`prepare`** reads identity (session, agent and task from `X-Prefixwise-*` headers or body
   fields, which are stripped before forwarding), then builds the body to forward:
   - it chains the provider's own diagnostics (Anthropic `diagnostics`, OpenAI
     `prompt_cache_options.comparison_response_id`) so the provider's miss reason is recorded
     beside Prefixwise's;
   - with `--engine` and `--kv-events`, it adds `session_id` and `vllm_xargs` so the engine
     tags its KV events with the session;
   - with an opt-in fix (`--fix canonical_tools`, `auto_breakpoints` or `cache_key`; `--optimize` for
     the proven ones), it sorts the tools and their schema keys, adds cache markers, or adds a `prompt_cache_key`.

   Every added field is tracked (`ctx["injected"]`); those fields and an opt-in fix are the only changes it makes. `prepare` also
   computes the request's facts for sub-reasons and registers it as in flight for its prefix.
2. **Forward.** If the upstream answers 400/422 naming a field Prefixwise added, the request is
   sent again exactly as the client sent it; after a second rejection that field is no longer
   added for that provider (`_undo_rejected`). Prefixwise never turns a working request into
   an error.
3. **`finalize`** runs when the response is complete (under one lock, so each turn is compared
   with the turn recorded just before it):
   - **fingerprint** the request as the provider received it into blocks in prefix order,
     four hashes each (`raw`, `canonical`, `masked`, `unspaced`);
   - take the **engine verdict** from the KV events, if any;
   - build a **snapshot** and **classify** it against the previous snapshot of the same lane
     (session, model);
   - add a **sub-reason**, **price** the request and its avoidable part, write the **ledger
     row**, and export it to **Prometheus** and **OpenTelemetry**.

   If any of this fails, `finalize_safely` lets the response through and leaves a
   `not_recorded` row: the client already paid for that response.
4. **The response goes back unchanged**, with the verdict in `X-Prefixwise-Request-Id`,
   `-Cause`, `-Legit` and `-Avoidable-Tokens` headers. A stream is relayed as it arrives, so its
   verdict is recorded when it ends and served at `GET /requests/<id>`.

## Parts

| module | job |
|---|---|
| `proxy.py` | the edge as an HTTP proxy: request lifecycle, fingerprinting, upstream forwarding, streaming relay, the engine join's request side, routes (`/v1/*`, `/tasks`, `/requests/<id>`, `/ledger`, `/engine`, `/health`, `/metrics`, `/api/v1`); builds one `TurnRecord` per request and hands it to the collector |
| `records.py` | `TurnRecord`: what an edge hands the collector (hashes, positions, counts, usage; never text), with its wire form and version |
| `transport.py` | records over the wire: `Sender` (one thread per edge, bounded queue, batches to `POST /api/v1/ingest`, retries with backoff, drops counted) and `RemoteCollector` (the edge's stand-in for a collector elsewhere) |
| `log.py` | the record log: `RedisBackend` (an edge appends each record to its session's partition of a Redis Stream) and `LogConsumer` (a collector reads its partitions in order through a consumer group, acknowledges after the row is written, replays at start to rebuild its state) |
| `sinks.py` | ledger sinks: a copy of every committed row to a JSONL file or ClickHouse (`INSERT ... FORMAT JSONEachRow` on the bounded sender), never on the ledger's critical path |
| `collector.py` | the control plane: per-conversation state (lanes, bounded by `PREFIXWISE_MAX_SESSIONS`, default 10,000), classification, sub-reasons, pricing, the ledger write; `ingest(record)` and `ingest_failure(record)` take records in (serialized by one lock); `chain_parent` and `stitched_opening` answer the edge's two request-time questions |
| `threads.py` | Anthropic message threads: each thread's conversation by response id, held in memory on the edge as compact JSON (an hour after its last use at most, LRU: `PREFIXWISE_THREAD_SECONDS`, `PREFIXWISE_THREADS`, `PREFIXWISE_THREAD_BYTES`), so a continue request is judged as the conversation it stands for; reads a server-side fallback's `fallback_message` entry |
| `fingerprint.py` | splits a request into blocks in the provider's prefix order; `raw` (the content as sent), `canonical` (sorted keys, NFC, fixed separators), `masked` (dates, ids, numbers masked) and `unspaced` (whitespace inside strings removed) hashes; HMAC for all of them when a key is set |
| `classifier.py` | `RequestSnapshot` → one `MissCause`, `legit` (waste or expected), evidence text, secondary causes |
| `details.py` | sub-reasons (`ttl_shortened`, `lookback_exceeded`, `markers_ignored`, `sent_before_cache_written`, `shared_prefix_not_reused`, `thinking_stripped`, `cache_key_changed`, `host_restored`, `output_rerendered`, `session_header_dropped`, `volatile_prefix_at_start`, `wait_tool_added`, `wait_outlasted_cache`), each with strict preconditions (`whitespace_only` and `read_step_inferred` come from `classifier.py`, `provider_switched` from `collector.py`) |
| `diagnostics.py` | maps Anthropic's 6 and OpenAI's 9 native miss reasons onto the taxonomy; scores agreement (provider "no verdict" answers are not scored) |
| `engines.py` | the engine join: `EngineEvents` (one vLLM cache), `SGLangEvents` (SGLang), `EngineFleet` (several caches: vLLM ranks or replicas, SGLang ranks) |
| `fixes.py` | the opt-in fixes (`canonical_tools`, `auto_breakpoints`, `cache_key`), their evidence, and the fix advice per cause |
| `lifetime.py` | observed cache lifetimes, learned per provider and model where none is stated |
| `compaction.py` | what a history edit cost: the tokens rewritten before the edit because of where the breakpoints were, and whether a compaction paid back |
| `pricing.py` + `prices.json` | dated price table (provider pages, with source and date); unknown rate means no dollar figure, never an invented one |
| `ledger.py` | SQLite (schema 18): `entries` (one row per request) and `tasks` (outcomes); migrates in place |
| `metrics.py` | every metric defined once; the CLI, API and export all call `query` |
| `findings.py` | the plain-English report: what the cache did, what the waste cost, the fix for each cause |
| `html_report.py` | `prefixwise report --html`: the report as one self-contained page (totals, where the money went, causes, fixes, the costliest sessions turn by turn); it fetches nothing and runs no script, and embeds the report's JSON |
| `explain.py` | `prefixwise explain`: the fingerprinting and classifier on saved request bodies, offline |
| `api.py` | `/api/v1`: summary, breakdowns, time series, request rows, session turns, findings, fixes, prices, the metric catalog, explain, tasks, ingest |
| `prom.py`, `otel.py` | Prometheus exposition with bounded labels; OpenTelemetry GenAI spans with `prefixwise.cache.*` |
| `sdk.py` | `Recorder`, `wrap`, `session` (also the package's exports, with `asgi.py`'s middleware, in `__init__.py`) |
| `bedrock.py`, `converse.py` | Claude on Amazon Bedrock from boto3 (`converse`, `invoke_model`); Bedrock's Converse format read as Anthropic's |
| `gemini.py` | Gemini's `generateContent`: blocks, parameters, usage |
| `asgi.py` | `PrefixwiseMiddleware`: the edge as ASGI middleware inside vLLM (`--middleware`) or any Starlette app |
| `litellm_callback.py` | `PrefixwiseCallback`: classifies the body LiteLLM actually sent |
| `importers.py`, `gateway_import.py` | Claude Code and Codex log import; a gateway's request log replayed through the pipeline (`Replay`: calls in the order of their own times, on their own clock) |
| `intake.py` | the copy intake on `prefixwise collect`: a gateway's copies of its calls, queued (bounded), held a short window, judged through `Replay` |
| `intake_pool.py` | the copy intake across worker processes (`collect --intake-workers N`): each session's copies to one worker, by its session id; a worker that dies is started again, and the copies it held are counted |
| `auth.py`, `keyfile.py` | who may call `serve` and `collect`: an authenticator turns a credential into a principal (name, scopes `proxy`, `ingest`, `read`, `admin`, and an org), checked once per request before the body is read; the key file stores each key as the SHA-256 of its token and is read again when it changes; plugins and an audit hook |
| `nofollow.py` | HTTP requests that never follow a redirect, for every request Prefixwise sends with credentials (the upstream, the engine checks, the ClickHouse sink) |
| `check.py`, `pytest_plugin.py` | `prefixwise check`: the CI gate (findings, allow-list, baseline, projection); the plugin that names each test as a scenario |
| `demo.py` | `prefixwise demo`: a scripted agent against the built-in mock |
| `trace_file.py` | `prefixwise inspect`: one trace file read back, offline and read-only (a ledger as JSON Lines, or OTLP JSON), with the size and record limits every offline reader shares |
| `registry.py` | named exports: `discover`, `describe`, `doctor`, `observe` and `diagnose` (by `--app`, or one file), and the same answers under `/api/v1/apps`; reads `<registry>/<app>/trace.jsonl`, never runs an app |
| `execution.py`, `agent_findings.py`, `step_observations.py`, `repeated.py`, `generation.py`, `accelerator.py`, `durations.py` | what `observe` and `diagnose` measure in one trace, apart from cache verdicts: records, sibling overlap and latency; agent findings (failures, latency-limit crossings, exporter-attested repeated inputs); optional generation measurements; a separate nvidia-smi summary, never joined to an operation |
| `trace_filter.py` | `prefixwise filter-trace`: a structural copy of an export, built as new records (ids replaced, free text and names dropped); not anonymous |
| `export_readers.py` | OpenInference and Langfuse JSON exports, read as measurements only: a missing count stays unknown, never zero |
| `application_map.py`, `request_timeline.py` | one trace's spans with their direct parents, operations and gaps; one request's engine timeline, joined by explicit id only |
| `block_trace.py` | prompt-prefix overlap in a trace of block ids, with no ledger written (a matching prefix is not evidence of a hit) |
| `change_history.py` | which configuration changes came before an observed regression, from a local history (sequence, not cause) |
| `allocation.py` | a supplied USD total against ledger costs by customer, feature and team, for one org |
| `next_step.py` | the report's "What to change first" and "Compare after fix" |
| `setup.py` | `prefixwise setup`: stack candidates from supplied dependency files and metadata, offline |
| `client.py` | `prefixwise.client.Client`: the `/api/v1` reads, task submissions and trace-export calls from Python (HTTPS except on loopback, no redirects) |
| `cli.py` (`__main__.py` runs it) | `demo`, `serve`, `collect`, `run`, `check`, `report`, `import`, `explain`, `export`, `task`, `fixes`, `prices`, `prune`, `request`, `keys`, `outcomes`, `setup`, `inspect`, `filter-trace`, `discover`, `describe`, `doctor`, `observe`, `diagnose`, `optimize` |

## How a cause is decided

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/decision-dark.svg">
  <img alt="How Prefixwise names a cache miss: a flowchart of the classifier's checks in order, from first turn and changed prompt parts to a hit, engine evidence, retry, expiry, routing, and unknown" src="figures/decision-light.svg">
</picture>

The classifier (`classify(prev, curr)`) compares a request with **the previous turn of its own
conversation**: the same session and model (a lane, so a side call to a small model never masks a
cause on the main thread), and the same thread within it. A thread is known by its opening
message; the proxy remembers each conversation's latest turn (up to `PREFIXWISE_LANE_THREADS`,
default 64, per lane; one conversation costs one snapshot, about 0.75 kB per message), so parallel subagents
interleaving in one session are each compared with their own last turn, however long the others
ran in between, and the provider's diagnostics are chained to that same turn (a Responses turn
sent with `previous_response_id` belongs to its parent's conversation and is compared with the turn
it names). Known limits: conversations that open with the identical message are treated as one;
past 64 conversations in a lane, or past 16,000 remembered blocks between them
(`PREFIXWISE_LANE_BLOCKS`; never fewer than 8 conversations), the least recently used one is forgotten; a request whose opening
is not remembered (a forgotten or never-seen conversation, a trimmed history) is compared with the
lane's latest turn, and each such request adds a remembered conversation. An earlier point of its
own conversation (its messages open the compared turn's: a record delivered late, a rewind) is not
blamed for a change in its conversation: it is judged by its own read (`none` if at least half of
its prompt came from the cache, else `unknown`); a change in its tools or system prompt is still
named. The specification
is [ALGORITHM.md](ALGORITHM.md); this is its outline. The
first rule that fires wins; later ones are kept as secondary causes. In order:

1. **No previous turn:** `none` if the cache served at least half of it (an entry written before it), else
   `first_write` (or `fork_boundary` for a forked session's first turn).
   **Another model:** `model_switch`. **A new conversation in the session** (its opening message
   matches none of the remembered conversations and its system prompt differs beyond dates and
   ids: a subagent of another type): `first_write`, or `none` if the cache served most of it. **The previous turn was too short to cache at all:** `below_min_prefix`, whatever
   else changed. All expected, not waste.
2. **The first part of the prompt that changed**, in the provider's prefix order (Anthropic and
   OpenAI: tools, system, messages, tool results; a self-hosted engine's template: system first),
   compared by block hashes, not text:
   - tools: `tool_reserialize` if the same tools were re-serialized (canonical equal, raw
     different), else `tool_catalog_change`;
   - system: `volatile_system` if only a date, time or id changed (masked hashes equal), else
     `system_edit`;
   - messages: `history_edit`, or `compaction_rewrite` when the client signalled a compaction.
     Another opening message with no compaction event is a new conversation, not an edit, when
     the previous request was a single message, or this one is a single message in a session that
     names no conversation: it is judged by what the cache read (`none`, or `first_write`; on
     Anthropic, when the previous request cached the tools and system prompt at a marker this one
     repeats and nothing was read, by the expiry and routing rules of step 4);
   - tool results: `tool_result_mutation`, or `compaction_rewrite` after a compaction.

   Facts from the responses overrule a change: nothing was read and the previous turn had left
   nothing in the cache (on Anthropic, a marked part too small to cache: `below_min_prefix`; or
   one clearly large enough whose markers were not honoured: `unknown`);
   nothing was read and the entry was older than the cache's TTL (it had expired anyway:
   `ttl_expired`); or the cache still served all of the prefix the previous turn could share (the
   change cost nothing: `none`). The change is kept as a secondary cause either way. A change that
   broke reuse part-way is priced for the part it cost: the reusable prefix minus what was read,
   never the whole prompt.
3. **Prompt unchanged:** `param_rendered` (a parameter that renders into the prompt changed;
   `ttl_expired`, with the parameter kept as a secondary cause, when nothing was read and the
   entry was older than the cache's TTL),
   `below_min_prefix`, `breakpoint_misplaced` (Anthropic with no breakpoint, one after
   volatile content, or one left early while the stable prompt grew past it: the cache serves
   all it holds and the stable tail is paid uncached every turn). With no breakpoint at all and
   nothing read more than an hour after the previous turn was sent, `ttl_expired`: no marker
   would have kept the entry.
4. **Nothing changed in the request**, judged from usage (absent usage is `unknown`, never a
   zero read as evidence):
   - a **hit**, `none`: at least half of the reusable prefix was read from cache;
   - `below_min_prefix` on Anthropic when the previous turn carried `cache_control` and still
     read and wrote nothing (what its marker covered was too small to cache), and nothing was
     read now; `unknown` when what it covered was clearly above the minimum (the markers were
     not honoured);
   - engine evidence: a confirmed `evicted`, or a confirmed `routing_miss` across caches;
   - `retry_replay`: the identical request again within a minute, less than half read;
   - with one self-hosted engine and no event evidence: `evicted`, inferred and said so (with
     several caches known, `unknown` instead);
   - `ttl_expired` when the entry's age exceeds the cache's TTL, `routing_miss` when less than half
     was read within it. The age runs from when the previous turn was sent to when this request
     was sent: a provider counts an entry's lifetime from the request that wrote or read it, so
     that turn's generation time is part of it. The ledger's `gap_seconds` is the idle time, from
     the previous turn's response to this request's send (this request's own generation time is
     not idle time); `cache_age_seconds` is the age. The retry rule and observed lifetimes use the
     idle time;
   - otherwise `unknown`, with the evidence that was missing. Prefixwise never guesses.

Then `details.py` may add a sub-reason, and may refine a cause where a precondition proves it
(for example `ttl_shortened`: 1 hour was asked, Anthropic kept the write 5 minutes, so the miss
is `ttl_expired`). The provider's own reason, when it gives one, is recorded beside the cause
and scored for agreement, but never overrides it.

`legit` is separate from the cause: a first request or a model switch costs tokens but is not
waste; `avoidable_tokens` and `avoidable_cost` count only waste.

## The engine join (self-hosted vLLM and SGLang)

Hosted providers say what they read from cache; they never say *why* they did not. Behind a
self-hosted engine Prefixwise can find out, from the engine's KV-cache events (ZMQ). Full
design and limits: [ENGINES.md](ENGINES.md).

- **One cache** (`EngineEvents` for vLLM, `SGLangEvents` for SGLang): Prefixwise sends its
  session id; the engine tags the blocks it stores with it. At the response, the block where
  the cache read stopped decides: removed means a **confirmed eviction**; still on the GPU
  means the token prefix changed although the request did not. "Not an eviction" is claimed
  only when nothing can make it wrong (stream caught up, no lost messages, full attention only,
  one request of the session in flight).
- **Several caches** (`EngineFleet`: vLLM data-parallel ranks or replicas behind a router, SGLang
  data-parallel ranks): the
  cache that served a request is the one whose stream reported the session's blocks after the
  send, so the router need not say. A turn served by another cache, while the previous one
  still holds the very block this turn needed, is a **confirmed routing miss**. A replica that
  disconnects is forgotten; nothing is claimed across the gap.
- **Offload tiers** (LMCache, SGLang HiCache): a prefix restored from CPU memory counts as a
  hit, so only prefixes lost from every tier are evictions.

## Data

- **The ledger** is the single store: one `entries` row per request (identity, cause, detail,
  legit, tokens split into uncached / cache read / cache write, cost, latency, Prefixwise's own
  overhead, evidence, provider reason, status and error for failed requests) and one `tasks`
  row per task outcome, for **tokens per successful task**. Failed requests are rows too, so
  error rates exist and every rate has an honest denominator. Old rows are removed with
  `prefixwise prune`.
- **`metrics.py`** defines each number once. `report`, `/api/v1`, `export` and the findings all
  read through it, so the same question gives the same answer everywhere.
- **Live telemetry** is written per row as it is recorded: Prometheus counters and histograms
  (labels bounded to provider, model, cause and error; no session ids) and, when enabled, an
  OpenTelemetry span. Inside an application, spans go to its tracer provider; Prefixwise
  installs one only as its own process (`serve`, `run`).

## Rules every part keeps

- **Never a guess.** A cause, a sub-reason or an engine verdict is claimed only when its
  evidence holds; otherwise `unknown` or no detail, with the reason. Every false claim a review
  found became a test that must produce no claim.
- **Fail open.** Recording, classifying, exporting or telemetry can never break, delay beyond
  its bound, or change a request. Errors are reported once and the call goes through.
- **The client's request is the client's.** Prefixwise adds only tracked diagnostic fields and
  removes them if an upstream refuses them; rewrites happen only with an explicit opt-in fix.
  It sends no session-affinity header. (The opt-in `cache_key` fix sends OpenAI a `prompt_cache_key`, which
  OpenAI also routes by.)
- **No prompt text.** Hashes (HMAC when a key is set), counts, Prefixwise's own words, the names of
  the tools a conversation called (`waited_on`, unkeyed; never their input or output), the owner
  labels the customer chose (`team`, `org`, `project`, as given), the request's `tag` (as given) and the edge's name and version. One
  exception, in memory on the edge only: an Anthropic message thread's conversation (system prompt,
  tools, messages, replies; not `mcp_servers` or `container`), held as compact JSON so a continue
  request can be judged as the conversation it stands for, and for two minutes the turn of a continue
  whose thread is not known yet. Also in memory only: a copy a gateway sends the copy intake, from when it arrives
  until its response is judged (at most 20,000 copies and 256 MB of their JSON). A thread is dropped an hour after its last use (one background sweep), and bounded at 256 threads and 256 MB (`PREFIXWISE_THREAD_SECONDS`,
  `PREFIXWISE_THREADS`, `PREFIXWISE_THREAD_BYTES`). Never in the ledger, a record, a sink, a span or
  a log.
- **Bounded memory.** Per-session state, block indexes and in-flight checks all have caps.
- **Stdlib core.** The proxy, classifier and ledger need only Python 3.10+. Extras are opt-in:
  `[engines]` (pyzmq, msgspec), `[otel]` (OpenTelemetry SDK and OTLP exporter), `[log]` (redis); the SDK
  wrappers and the LiteLLM callback use whatever SDK the application already has.

## An edge in Rust

`rust/prefixwise-edge` is an **edge** for gateways written in Rust, in the gateway's own process. It is a port, not
a second design: it must build what the Python edge builds, byte for byte. The seam between them is the
**conformance fixtures** (`tests/edge_fixtures/`): `tools/edge_fixtures.py` runs request shapes through the proxy's
own `prepare` / `finalize` with a fixed key, salt and clock and saves the result; `tests/test_edge_fixtures.py`
fails when the Python edge changes a record and the fixtures were not regenerated; the crate's tests replay every
fixture and compare.

It ports so far: block extraction for Anthropic Messages and OpenAI Chat Completions and Responses, the four hashes
with their volatile kinds and segment digests, the request facts and the turn record with its wire form (the
fixture tests compare the bytes sent to the collector), and a sender like `transport.Sender` (one tokio task, a
bounded queue, batches to `POST /api/v1/ingest`, retries with backoff, drops counted, never blocking the caller),
a stream reader, what a turn's record says about the edge's other requests (in flight with the same prefix, other
sessions' writes and prefixes: tested by sequence fixtures, several turns through one edge), and two ways in for a
gateway: `Edge::record` (one background thread builds records off the async
runtime) and a tower layer, which must sit around the outbound provider call, not the inbound route, since a router
translates the body it receives into the one the provider caches. It does not port Gemini, Bedrock, Azure's and Google Cloud's
own paths, Anthropic message threads beyond one request, the engine join or the fixes; the crate's README lists
these and the few inputs where the two can differ.

Unlike the Python edge, it sheds its own work under load: past half of its queue, a rising share of turns is recorded
with their cheap facts only (usage, timing, model, labels; no fingerprints), and the collector writes each as a row
with its tokens and cost and no verdict (cause `unknown`, detail `shed_under_load`). `rust/prefixwise-copy` is the
other way for a Rust gateway: it fingerprints nothing, and posts a copy of each call to the copy intake.

## Extending it

- **Any change to the flow or the rule order:** redraw the flowcharts
  (`python docs/figures/make_architecture.py`); `tests/test_figures.py` fails until the committed
  SVGs match the script and the decision chart names every cause.
- **A provider or API shape:** block extraction in `fingerprint.py` (prefix order), usage
  normalization and diagnostics in `proxy.py` / `diagnostics.py`, prices in `prices.json` with
  source and date.
- **A change to what an edge records** (a block, a hash, a fact, the wire form): regenerate the conformance
  fixtures (`python tools/edge_fixtures.py`) in the same pull request, and port it to `rust/prefixwise-edge`
  until its fixture tests pass.
- **A cause or sub-reason:** a rule in `classifier.py` or `details.py`, with its preconditions
  stated, and tests for the scenarios that must *not* produce it.
- **An integration:** call `sdk.Recorder.record(provider, request, response, ...)` with the
  request as sent and the response as received; it never raises.
- **An engine:** an events class with `request_sent` / `request_done` / `discard` (see
  `EngineEvents`), and a startup check of what the engine reports about itself.

## How it is checked

- **Tests** (`tests/`, about 7,000): every cause and sub-reason, every no-claim case found in
  review, the real OpenAI, Anthropic and LiteLLM clients against the mock server, KV events
  over real ZMQ sockets with each engine's own wire structs, OpenTelemetry against an in-memory
  exporter and an end-to-end OTLP collector. CI runs them on Python 3.10 to 3.13, plus a Docker
  build, and checks both Rust crates (format, clippy, tests, the minimum Rust version; for the edge, every
  conformance fixture and an end-to-end run against one collector).
- **Live experiments** (`experiments/`, each with a dated run record): agreement with
  Anthropic's and OpenAI's own miss reasons, evictions on vLLM and SGLang (confirmed 5/5 from
  KV events), LMCache and HiCache restores (5/5 hits), routing misses across two vLLM replicas
  (confirmed 5/5), Claude Code and Codex log import on real logs.
- **Reviews:** every feature is reviewed independently against the source it plugs into before
  it merges; findings are fixed and become tests.
