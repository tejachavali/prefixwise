# Data first: what Prefixwise records, how metrics are defined, how they get out

Design note, 2026-11-07, with the schema kept current (16).

## Principles

1. **Record facts; derive metrics on read.** The ledger stores what was observed for each
   request (token counts by kind, timings, status, the verdict and its evidence). Every
   metric is computed from those facts in one place, so a better definition, or a new
   price table, applies to the whole history. Stored derived values (cost, avoidable
   tokens) are kept only as "as computed then", with the price-table date.
2. **Record every request, failures included.** A ledger of successful requests only
   biases every rate (survivorship). Failed requests get a row with their status and no
   verdict: an upstream error (`error` holds its type, or `http_<status>`), an unreachable or
   broken-off upstream (502), a stream cut off by the upstream before the model finished
   (`upstream_dropped`) or ended by its error event (the event's type), on every edge that reads the
   stream (the proxy, the vLLM middleware and `prefixwise.wrap`; through `wrap` with status 502), a stream the client left
   (`client_disconnected`, status 499), and a request or response Prefixwise itself could not
   read or record (`not_recorded`: the client still got its answer). A response that arrived
   without usage is not a failure: it is a verdict row (`unknown`), streamed or not.
3. **One definition per metric.** Each metric has a name, formula, unit, valid groupings
   and caveats, in one module (`prefixwise.metrics`). The CLI, the HTTP API, exports and
   any future UI call it; none computes its own. The catalog is served by the API, so the
   data documents itself.
4. **Never a silently partial number.** A sum over a group where some rows lack the field
   (rows written before schema 3) is null, not a partial total. Dollars say how many requests
   were priced.
5. **Ratios are ratios of sums.** A cache hit rate over a group is
   `sum(cached) / sum(prompt)`, never a mean of per-request rates (which overweights
   small requests and can reverse across groups).
6. **Get the data out in standard shapes.** Raw rows as JSONL/CSV; operational metrics in
   Prometheus format; per-request telemetry as OpenTelemetry GenAI conventions, so it lands
   in the tools teams already run. Prefixwise is not a second observability platform; it
   is the part that knows *why* a cache missed.
7. **Never prompt text.** Rows hold counts, causes, hashes, the caller's own labels (session, task, agent, and the
   owner: team, org, project; and the request's tag), the edge's name and version and, in `waited_on`, the name of a tool the conversation
   called (never its input or output).
   Exports never include block hashes. Prompt text is held in memory in three cases only, never in a row, a record,
   a sink, a span or a log (SECURITY.md has the bounds): an Anthropic message thread's conversation, on the edge
   that judges it; the body the LiteLLM callback is about to classify; and a copy a gateway sent the copy intake
   (`POST /api/v1/copies` on `prefixwise collect`), from when it arrives until its response is judged.

## Facts per request (schema 18; a field says the schema it came with when later than 3)

Already recorded: session, agent, task, provider, model, cause, legit, prompt/cached/
completion tokens, avoidable tokens and cost, cost and price date, native reason, fixes
applied, classifier version, request id, time.

Added (observed today, previously dropped):

| field | why |
|---|---|
| `status`, `error` | failed requests are rows too: error rates, unbiased denominators |
| `api`, `stream` | chat / responses / messages / generate_content (Gemini); streamed or not |
| `uncached_tokens`, `cache_write_tokens` | the token breakdown behind cost and hit rate |
| `latency_ms`, `overhead_ms` | upstream time (to the last byte); Prefixwise's own processing time |
| `ttft_ms` (schema 18) | a streamed answer's time to its first bytes, in whole milliseconds from the request's send: they come once the prompt has been read, from the cache or not, so beside `cached_tokens` it shows what a cache hit is worth in time. Measured by `serve`, `run`, `wrap` (the SDK's first event), the vLLM middleware and the Rust edge's layer; from LiteLLM's `completion_start_time`; and from a gateway log's or a copy's `ttft_ms`, `time_to_first_token_ms` or `completion_start_time`. Empty for an answer sent whole (it arrives at once), on failed and shed rows, for Bedrock's streams through `wrap`, and on older rows |
| `gap_seconds` | idle time: from the end of the turn this request was compared with to this request being sent. A stated TTL is compared with the entry's age instead (`cache_age_seconds`) |
| `evidence`, `secondary_causes` | why the verdict was given, in Prefixwise's own words |
| `divergence_role`, `divergence_index` | where the prompt first changed (system, tools, messages, ...) |
| `divergence_offset`, `divergence_span` (schema 11) | where inside that block, when it is a system prompt or a tool of 2 KB or more whose content changed: the byte offset and length of the first segment (a window of at most a grain of bytes, 64 or more by the block's length: a line, or a few short lines merged, or a piece of a long one, so not always the exact line; at most 256 per block) that differs, in the block's canonical JSON (the text in quotes, a line break as the two bytes `\n`). `prefixwise report --session` shows it as `system[0] @ 28,410–28,470 B`. Found from segment digests keyed with a random salt the edge makes when it starts and never writes or sends (the digests and a salt id travel in the turn record to a remote collector, inside a block's volatile kinds as `segments:...`, at most 256 a block; a collector up to 0.13.2 ignores them), so only when one edge process fingerprinted both turns; empty otherwise (never a guess), on other blocks, and on older rows. A sink row carries the keys only when they have a value |
| `schema_version` | rows say which schema wrote them |
| `cache_ttl_seconds` (schema 5) | the request's own cache lifetime: what its write was granted, or asked for (Anthropic 300 or 3,600; the `X-Prefixwise-Cache-Ttl` header; empty when unknown): what the 5-minute vs 1-hour advice reads |
| `unread_write_tokens`, `unread_write_cost` (schema 6) | a miss of the same conversation that replaced the prefix (or let it expire) and did not read back the previous turn's cache write, in whole or in part: a read that stops inside the stable system+tools prefix leaves the whole write unread. The tokens written and never read, and the surcharge paid to write them above sending them uncached (`prefixwise report`: "cache writes never read"; not part of avoidable cost) |
| `cache_age_seconds` (schema 9) | the age of the cache entry this request could read: seconds from when the turn it was compared with was sent (not when it ended: a provider counts an entry's lifetime from the request that wrote or read it) to when this request was sent. What a stated TTL is compared with, and what the 5-minute vs 1-hour advice reads (it falls back to `gap_seconds` on older rows). Empty on a first request and on a model switch |
| `missed_tokens`, `missed_cost` (schema 9) | what an expiry cost. On a `ttl_expired` row whose prompt had not changed (the classifier judged an unchanged prompt that came back short; in `import claude-code`, the same model, Claude Code version and system prompt across the gap, the same effort on models where effort is part of the prompt, and no diagnosis from Anthropic that names a change) and whose previous turn is known to have left something in the cache (its usage reports a cache-write count): the tokens that turn had left that this turn sent again (the shorter of the two prompts, no more than was left and no more than this request's own markers cover, which is what it read plus wrote, less what was read all the same; where its markers cover less than was left, only when its last marker is on a block the previous turn had marked too, which a log cannot show, so the import gives none there), and what they cost above reading them in USD (at what this request wrote, the 1-hour part first since it comes first in a prompt, and as plain input beyond what it wrote). Not waste, so never also in `avoidable_tokens`: nothing in the request was wrong, but it is on the bill. It is a gross figure: what was paid again, before the cost of anything that would have kept the entry (a 1-hour cache costs more to write, and no stated lifetime is longer than an hour). Empty on every other row: an expiry of a prompt that had also changed, a previous turn that left nothing, or usage on either turn that reports no write count (every provider but Anthropic today, and a compatible server that leaves the count out), an engine's eviction, a compaction, a new tool or another model, and rows from before 0.12.9 (0.12.8 was not published). Metrics: `missed_tokens`, `missed_cost_usd`, `requests_missed`, `requests_missed_priced` |
| `priced_model` (schema 10) | the id an Azure row was priced by, `azure/<zone>/<model>`: the model the response named, or the one declared behind the deployment, in the zone it was declared in. Its `model` is the deployment as sent, so the report's "priced at a related model's rate" note reads this. Empty on every other row, and on older rows; a sink row carries the key only when it has a value |
| `instructions_uncached_tokens`, `instructions_uncached_cost` (schema 12) | a finding beside the verdict, never a cause: OpenAI's Responses API on a model that appends top-level `instructions` after `input` (GPT-6.2 and later, by OpenAI's prompt-caching guide; on a declared Azure deployment, by the declared model only) bills them uncached on every request. On a row whose instructions were the compared turn's and that read something of its prefix, so a leading `developer` message would have been read from the cache: an estimate of the instructions' tokens (their block's share of the request's bytes times its prompt tokens; for a turn continuing a stored response, over the conversation it continues) and what they cost above a cache read in USD. Never more than the row's uncached tokens less its `avoidable_tokens`, so no token is counted twice (on these models the classifier compares the instructions where they are sent, before the input, so a miss's avoidable count can already hold them). Avoidable, but not in `avoidable_*`, which are the cause's: a hit keeps `cause` `none`. Empty on every other row, and on older rows; a sink row carries the keys only when they have a value. Metrics: `instructions_uncached_tokens`, `instructions_uncached_cost_usd`, `requests_instructions_uncached`, `requests_instructions_uncached_priced` |
| `rebuild_overhang_tokens`, `rebuild_tokens`, `rebuild_cost`, `compaction_shrink_tokens`, `compaction_saving_cost`, `rebuild_basis` (schema 13) | what a history edit cost, on the edit's own row (`history_edit`, `compaction_rewrite`, `tool_result_mutation`, or `ttl_expired` with one of them secondary: an edit made after the cache had expired). A provider rebuilds its cache from the last cached point at or before the first changed block, not from the change. `rebuild_overhang_tokens`: the unchanged tokens before the first changed block that were written again instead of read, because no cached point sat closer to the change; empty when it is not known (the request carries no `cache_control`, so where an automatic cache stops is not seen: OpenAI, Gemini; or no cached-token count) and on an edit after expiry. `rebuild_tokens`: every token of what the previous turn had cached that was written again (the overhang, then the edited part as it now is), and `rebuild_cost` what writing them cost above reading them, in USD at what the request wrote (0 after expiry). **These overlap `avoidable_*`:** on a wasteful edit (`history_edit`, `tool_result_mutation`) the avoidable tokens already count what was cached and not read, so the overhang, the rebuild and its cost are a part of them and of the avoidable cost, capped at them; never add them. On `compaction_rewrite` (legitimate, no avoidable tokens) they stand alone. `compaction_shrink_tokens`: how many fewer tokens every later turn reads (0 or less when the edit did not shorten the prompt), and `compaction_saving_cost` what that saves a later turn at the read rate. Every figure is an estimate: where the changed block starts and the shrink come from the blocks' share of the request's bytes. `rebuild_basis` says what the rest stands on: `measured` (the provider's read and write counts), `estimate` (a read count, no write count: what the previous turn held is taken as its whole prompt) or `unknown` (no read count: the other figures are empty). Hashes, sizes and usage only, never prompt text. The report weighs them over the later turns of the session (`history_edits` in `prefixwise report --json`: status paid back, not paid back, pending, free, unknown); the status is not a column, since it depends on the rows after the edit and on when the report is made, so `prefixwise export` carries the figures, not the status. Empty on every other row, and on older rows; a sink row carries the keys only when they have a value |
| `cache_markers_from` (schema 13) | who placed the request's cache markers, when not the client: `litellm` when the LiteLLM callback saw LiteLLM's cache-control hook named for the call (`cache_control_injection_points`), or markers in the body LiteLLM sent and none in the caller's request. The rebuild overhang's fix then names LiteLLM's injection points. Empty otherwise |
| `waited_on` (schema 14) | what the conversation was waiting on before this request, from what came in since its previous response: `tool:<name>` (tool results, named by the tool call the last one answers; `tool` alone when that call is not in the request or its name is not a plain identifier of at most 64 letters, digits, `_`, `.` or `-`), `message` (a user message: a person, another agent or a notice, which a request does not tell apart). From Claude Code's logs, which do: `person`, `parent_agent` (a parent agent's message to a subagent), `agent` (another agent's message, a subagent reporting back) or `background_task` (a background job's notification); a reminder Claude Code adds itself is not counted. A label or a tool's name, never text: the ledger now holds the names of the tools a conversation called (never their inputs or results; SECURITY.md). Live, on an OpenAI Responses request that continues a stored response (`previous_response_id`), the call is not in the request, so the label is `tool` alone. `report` groups the `ttl_expired` rows by it. Empty where nothing says, and on older rows |
| `team`, `org`, `project` (schema 15) | who the request belongs to (the owner, in GLOSSARY.md), as the edge knew it. Through the LiteLLM proxy: the virtual key's team (`user_api_key_team_alias`, else `user_api_key_team_id`), organization (`user_api_key_org_alias`, else `user_api_key_org_id`) and project (`user_api_key_project_alias`, else `user_api_key_project_id`), from the call's metadata; never the key, its hash or `user_api_key_alias`. Through `serve`, `wrap`, `import gateway` and the copy intake: the `X-Prefixwise-Team`, `X-Prefixwise-Org` and `X-Prefixwise-Project` headers (a gateway log entry's or a copy's own `team`, `org` and `project` fields where its headers name none). Labels the customer chose, stored and sent as given, like session ids (SECURITY.md); one that is not a plain label (64 characters at most of letters, digits, `_`, `.`, `-`) is dropped, and a LiteLLM alias that is not one (`ML Platform`, with a space) falls back to the id, so the report shows that team's id. Empty when nothing named one (`prefixwise report --by team` shows "(no team)"), and on older rows. A dimension and filter in `/api/v1`. A failure record sent to a collector elsewhere has no prompt blocks, so these travel on one block made to carry them (`records.CARRIER_ROLE`) |
| `edge` (schema 15) | the edge that recorded the request, with its version: `litellm/<version>` (the LiteLLM callback, LiteLLM's installed version), `prefixwise-proxy/<version>` (`serve`, `run`), `prefixwise-wrap/<version>` (`prefixwise.wrap` and `Recorder`), `prefixwise-asgi/<version>` (the vLLM middleware), `import-gateway`, `prefixwise-intake/<version>` (the copy intake on `prefixwise collect`, unless the copy names its sender: `my-router/1.4.0`), `import-claude-code`, `import-codex`. Gateways do not log their own version, so the edge records it; grouped by day it shows whether caching changed when the edge did. Empty on older rows. A dimension and filter in `/api/v1` |
| `tag` (schema 17) | what the caller marked the request as (Tag, in GLOSSARY.md): an experiment, a prompt version, a rollout. From the `X-Prefixwise-Tag` header, through `serve`, `run`, `wrap` (in a call's `extra_headers`), the vLLM middleware, the Rust edge, `import gateway` and the copy intake (a log entry's or a copy's own `tag` field where its headers name none), and the LiteLLM proxy (the client's header). One per request; a plain label, stored and sent as given, by the owner's rules above: any other value is dropped. It changes no verdict. Empty when the request had none, for LiteLLM used in process, and on older rows. A dimension and filter in `/api/v1` |
| `cache_write_12h_tokens` (schema 16) | of `cache_write_tokens`, those OpenAI's usage reports as written with 12-hour retention (`cache_write_tokens_details.ttl_12h_tokens`, under `input_tokens_details` on the Responses API, or `prompt_tokens_details` from a compatible server or LiteLLM); the 30-minute part is `cache_write_tokens` less this. What the 12-hour writes were priced as, so a reader can tell how long a write lives without working it back from `cost_cache_write` (which is exact only at the rates it was priced with). Empty when the usage gives no split, which is not the same as 0 (a split with no 12-hour writes): OpenAI's Chat Completions usage, LiteLLM 1.108 on the Responses API, `import codex` (Codex's session logs keep only the total, `cache_write_input_tokens`), Anthropic and Gemini rows, and older rows |
| `lifetime_evidence` (schema 8) | on a provider that states no cache lifetime: 1 when this turn's unchanged prefix was still read after its idle gap, 0 when it came back short (under half, and not explained by a changed cache key); empty otherwise, and on a turn a server-side fallback model wrote (another model's cache). What the observed cache lifetime per model is learned from (`prefixwise report`) |
| `cost_cache_read`, `cost_input`, `cost_cache_write`, `cost_output` (schema 7) | the request's cost split by what it paid for: tokens read from the cache, new uncached input, cache writes, output. They sum to `cost`; empty when unpriced, and on rows written before schema 7. The report's "Where the bill went" line, and the share that re-reads context already cached (a floor a better hit rate does not lower) |
| `detail` (schema 4) | the why behind the cause, where the evidence allows: `ttl_shortened`, `lookback_exceeded`, `markers_ignored`, `sent_before_cache_written`, `shared_prefix_not_reused`, `thinking_stripped`, `cache_key_changed`, `host_restored`, `output_rerendered`, `session_header_dropped`, `volatile_prefix_at_start`, `wait_tool_added`, `wait_outlasted_cache` (`prefixwise.details`), `whitespace_only` and `read_step_inferred` (`prefixwise.classifier`, from the blocks alone and from the smallest read seen) and `provider_switched` (`prefixwise.collector`, from the model each response names); `shed_under_load` on a turn an edge did not fingerprint because its queue was full (cause `unknown`, its tokens and cost kept, the shedding rate in its evidence; left out of the unexplained share); `usage_only` on a request `import gateway` read from a usage log's line, which holds no request body (cause `unknown`, its tokens and cost kept, what the usage shows in its evidence; not judged, and left out of the unexplained share); a dimension and filter in `/api/v1` |

## Metrics (v1 catalog)

Defined once in `prefixwise.metrics`, groupable by cause, detail, session, agent, model, provider,
task, api, status, error, divergence, waited_on, team, org, project, tag, edge, cache (`hit` when at least half the prompt was read from the cache, else `miss`), day/hour:

- requests, failed requests, error rate
- `placement_confirmed` and `placement_inferred`: successful `routing_miss` and `evicted` requests
  whose evidence starts with `confirmed:` or `inferred:`, respectively. Group by `cause` to see each
  separately. In `report --json` these findings include `evidence_tiers` with `confirmed`, `inferred`
  and `unmarked` counts. Missing or unrecognized tags count as unmarked, not as confirmation.
- prompt, cached, uncached, cache-write, completion tokens
- cache hit rate = cached / prompt
- avoidable tokens, avoidable share = avoidable / prompt
- cost, avoidable cost, priced requests (dollars cover priced requests only, and say so)
- cost of cache re-reads, new input, cache writes and output (requests priced since schema 7)
- waste requests (verdict says the miss was avoidable)
- tokens per successful task, cost per successful task (the report's "Tasks" lines add what the failed tasks
  took of it, what was avoidable on those tasks and the cause that wasted most; `tasks` in `report --json`)
- latency p50/p95, time to first token p50/p95 (streamed answers), Prefixwise overhead p50/p95 (requests with a verdict; exact, computed in
  SQLite, so a query never loads a whole column)
- native agreement (where a provider gives its own reason)

## Task outcome coverage

Use the original SQLite ledger to check cost and coverage. Give every call for one unit of work the same
`X-Prefixwise-Task-Id`, unique across the ledger. Record whether the work met **your** acceptance criterion
(for example, whether a fix passed its tests). A model grade, successful HTTP response or cache hit is not
that outcome. Optionally say where it came from: `test` (an explicit test result), `ticket` (a ticket
status) or `human` (a person's assessment). These are categories, not names, links or ticket numbers.

Try it offline with two made-up tasks and three calls, including a retry:

```sh
work=$(mktemp -d)
python - "$work/work.db" <<'PY'
import sys
from prefixwise.ledger import Ledger, LedgerEntry
led = Ledger(sys.argv[1])
for i, (task, cost) in enumerate([("fix-1", 0.10), ("fix-1", 0.20), ("fix-2", 0.20)]):
    led.record(LedgerEntry(session_id="sample", agent_id="demo", provider="example", model="demo",
                           cause="none", prompt_tokens=10, cached_tokens=0, avoidable_tokens=0,
                           avoidable_cost=0, task_id=task, cost=cost, api="chat", request_id=f"call-{i}"))
led.close()
PY
prefixwise task fix-1 --success --source test --ledger "$work/work.db"
prefixwise outcomes --ledger "$work/work.db"  # the other task is still unknown
prefixwise task fix-2 --failure --source human --ledger "$work/work.db"
prefixwise outcomes --ledger "$work/work.db" --json
prefixwise export --ledger "$work/work.db" --with-outcomes -o "$work/private.jsonl"
prefixwise inspect "$work/private.jsonl"
```

If those tasks account for all calls and cost $0.30 and $0.20 respectively, the estimate is **$0.50 per
successful task**, not $0.30. Unlike `report`'s resolved subset, `outcomes` checks the entire selection.
It returns only aggregates, also available as `prefixwise.metrics.outcomes(ledger, since=None, until=None)`.

- `tasks_total` counts distinct nonempty IDs with selected requests, once across sessions and providers.
  `tasks_resolved` = `tasks_successful` + `tasks_failed`; the rest are `tasks_unresolved`. These count **current
  ledger labels**, not independently verified results. An outcome without a
  selected request does not count. IDs spanning different (org, team, project) tuples, including missing
  labels, count once in `tasks_mixed_scope`: their actual business outcomes are indeterminate. Reuse within
  one tuple cannot be detected.
- `--since` (inclusive) and `--until` (exclusive) select requests by recording time, not when an outcome was
  set. Use Unix seconds or a duration back from now such as `24h`. JSON reports bounds in seconds or `null`.
  `tasks_cut` counts selected IDs with any other request outside the window, even an error or undated row.
- `requests_all` = `requests_priced` + `requests_unpriced` + `requests_failed`. Failed calls have no verdict;
  even if they carry usage they may have been billed differently. `requests_unassigned` overlaps those counts.
  `priced_cost_usd` sums only finite, nonnegative costs recorded on verdicts, including failed tasks. It is
  `null` without such prices or on overflow. This is a price estimate, not a bill.
- `cost_per_successful_task_usd` divides that sum by `tasks_successful` only with an empty `blockers` list.
  Otherwise it is `null`: look for unresolved, cut or mixed-scope IDs, unassigned, failed or unpriced calls,
  `no_success` or `cost_overflow`. Even complete coverage cannot detect missing or pruned requests.

`outcomes` and `inspect` show counts by `status` and `source` (the `outcomes` array in JSON), not
identifiers. Missing status is `unknown`. Old results retain their success or failure with source `unknown`.
The ledger's current task label determines `report`, `outcomes` and `export --with-outcomes`. A different
result on a previous attempt does not override it. Two unsourced labels still allow a retry to replace
the first result. You can add a source to an agreeing label. Conflicting writes involving a source are
refused unless you [correct the result locally](#correct-or-reopen-a-task). `outcomes` reads without
migrating the file. Opening it for writing adds a nullable `tasks.source` column, a `task_history` table and
three triggers; the request schema is unchanged. Use the same version for all writers: 0.19.0 and older don't
check sources, so they can still change a sourced result. The triggers then leave the new result with source
`unknown` and, if the task still has requests, archive the old one.
Python: `led.set_task_outcome(task_id, True, source="test")`. On request rows, `task_success` accepts
booleans or integer 0 and 1, as written by SQLite and JSONL.

**Keep the export private:** unlike the reports, the file contains IDs. `--with-outcomes` takes a JSONL
snapshot with current `task_success` (1, 0 or null) and `task_source` on each selected call. Add
`--where task=fix-1` to inspect just one task. Without this option, raw exports and live sinks contain only the
outcome, if any, recorded on the call itself. Later labels don't update old files. `inspect` groups by
nonempty task ID in that file; it can't detect missing calls or labels outside the file. Malformed or
contradictory labels and IDs spanning teams or projects give an unknown result and source; as before,
`inspect` refuses files mixing organizations. A mixed-scope ID also appears as unknown in the ledger's
source breakdown, even if the coverage counts include its label. Neither HTTP nor tool status is a task
outcome. OTLP spans don't carry these ledger labels.

For JSONL, CSV and baseline exports, choose a trusted output directory. Ordinary files are published
atomically with owner-only permissions (0600). A symlink to an existing regular file you own, or a file
with multiple hard links, keeps its identity. After staging the export, Prefixwise sets that file to 0600
and copies the data in place. All names for it see the new data; that last copy is not atomic. Regular
files under Linux `/dev/shm` get the same protections. The ledger and its sidecars are never destinations,
including the writer lock beside the name passed to `--ledger` when that name is a symlink.
Give `-o` a file name: `report/` and `report/.` require a directory and won't overwrite `report`,
even through a link. For `--baseline`, omit `-o` to use the default file; an empty name is an error.

For streaming, `-o` accepts `/dev/stdout`, an existing named pipe or a symlink to one (waits for a reader),
or an open writable file or pipe descriptor named directly as `/dev/fd/N` or `/proc/self/fd/N` where supported.
This works with shell process substitution, for example `prefixwise export -o >(gzip -c > private.jsonl.gz)`
in Bash. Prefixwise does not truncate streams or change their permissions. Protect the pipe and any
redirected file yourself, for example by running in a private directory with `umask 077`.

### Correct or reopen a task

Continuing the example above, correct the failed task, then reopen it if the work needs another review:

```sh
prefixwise task fix-2 --replace --success --source ticket --ledger "$work/work.db"
prefixwise task fix-2 --replace --unknown --ledger "$work/work.db"
prefixwise outcomes --ledger "$work/work.db"  # one resolved, one unknown
```

A correction needs a current result and requests in a single scope. Supply the new source explicitly;
omitting it clears the old one. `--unknown` takes no source and removes the current result. Record the
next result normally. In Python pass `replace=True` and use `None` as the result to reopen.

Each changed `--replace` saves the prior result, source and recording time in the same transaction.
`led.task_outcome_history(task_id)` returns these prior labels oldest first, not a log of ordinary retries.
It also holds a sourced result that an older version overwrote.
History is **private ledger data**: it is keyed by task ID locally, never included in HTTP responses or
exports, and unavailable for a task spanning multiple scopes. Pruning the last request in a scope removes
history and clears source attribution for that ID so a different owner cannot inherit it. This also holds
when an older version prunes a ledger this version has opened for writing.

## Interfaces

- **Python:** `prefixwise.metrics.query(ledger, metrics, by=..., where=..., bucket=...)`.
- **HTTP (`/api/v1`, same token auth as the proxy), the main endpoints:** `summary`, `breakdown?by=`,
  `timeseries?bucket=`, `requests` (filter + paginate), `requests/{id}`, `sessions/{id}/turns`,
  `findings`, `fixes`, `prices`, `metrics` (the catalog), `POST explain`, `POST tasks`, `POST ingest`
  (all of them: [API.md](API.md)). Existing paths keep working.
- **CLI:** `report`, `fixes`, `prices`, `request` become renderers of the same calls;
  `prefixwise export --format jsonl|csv` for raw rows.
- **Prometheus / OpenTelemetry:** built; what each emits is in [prometheus.md](prometheus.md) and
  [opentelemetry.md](opentelemetry.md). There is no convention for cost or for a cache-miss cause:
  those are Prefixwise's own (`prefixwise.*`).

## What this is not

No dashboards beyond a report, no prompt storage, no streaming bus. Data leaves through
documented, versioned shapes.

## Reads never slow the proxy

Metrics, the API and exports read through their own read-only SQLite connection (WAL lets
readers and the writer run together), so a large query never holds the lock the proxy
records requests under.

An independent review of the first version found the task metrics defined twice (so the
report, the API and `/ledger` could disagree), percentiles that loaded every value under the
writer's lock, silently partial sums, and a response without usage counted two ways. All are
fixed above, each with a test that replays the case.

## Sinks (copies of the ledger)

`prefixwise collect --sink URL` (or `serve --sink`, or `PREFIXWISE_SINKS`) sends every committed row to a
sink as well: `file:///path/rows.jsonl` (one JSON object per line) or
`clickhouse://user:password@host:8123/db.table` (`clickhouses://` for TLS). The SQLite ledger stays the
store the report and the API read; a sink never delays a row and a failing sink is reported once. Rows
hold what the ledger holds, plus `recorded_at` (unix seconds). The ClickHouse table, created by you:

```sql
CREATE TABLE prefixwise.entries (
    session_id String, agent_id String, provider String, model String, cause Nullable(String),
    prompt_tokens Int64, cached_tokens Int64, avoidable_tokens Int64, avoidable_cost Nullable(Float64),
    task_success Nullable(UInt8), legit Nullable(UInt8), native_reason Nullable(String),
    classifier_version String, task_id Nullable(String), request_id Nullable(String),
    completion_tokens Int64, fixes Nullable(String), cost Nullable(Float64), price_as_of Nullable(String),
    status Int64, error Nullable(String), api Nullable(String), stream Nullable(UInt8),
    uncached_tokens Nullable(Int64), cache_write_tokens Nullable(Int64), latency_ms Nullable(Float64),
    overhead_ms Nullable(Float64), gap_seconds Nullable(Float64), evidence Nullable(String),
    secondary_causes Nullable(String), divergence_role Nullable(String), divergence_index Nullable(Int64),
    detail Nullable(String), cache_ttl_seconds Nullable(Float64), unread_write_tokens Nullable(Int64),
    unread_write_cost Nullable(Float64), cost_cache_read Nullable(Float64), cost_input Nullable(Float64),
    cost_cache_write Nullable(Float64), cost_output Nullable(Float64), lifetime_evidence Nullable(UInt8),
    cache_age_seconds Nullable(Float64), missed_tokens Nullable(Int64), missed_cost Nullable(Float64),
    priced_model Nullable(String), divergence_offset Nullable(Int64), divergence_span Nullable(Int64),
    instructions_uncached_tokens Nullable(Int64), instructions_uncached_cost Nullable(Float64),
    rebuild_overhang_tokens Nullable(Int64), rebuild_tokens Nullable(Int64), rebuild_cost Nullable(Float64),
    compaction_shrink_tokens Nullable(Int64), compaction_saving_cost Nullable(Float64),
    rebuild_basis Nullable(String), cache_markers_from Nullable(String), waited_on Nullable(String),
    team Nullable(String), org Nullable(String), project Nullable(String), edge Nullable(String),
    cache_write_12h_tokens Nullable(Int64), tag Nullable(String), ttft_ms Nullable(Int64),
    schema_version Int64, recorded_at Float64
) ENGINE = MergeTree ORDER BY (model, recorded_at);
```

**Older tables.** Every column of the first version of this statement (schema 6) is sent on every row, null when
empty. The columns added since are sent to ClickHouse only on a row that has a value for them. A row without one
has no key, and a table that has the column stores NULL there, its default (as in the statements above; a column
you gave a DEFAULT gets that default while `input_format_defaults_for_omitted_fields` is on, ClickHouse's default,
and NULL when it is off):

| column | schema | rows that have a value |
|---|---|---|
| `cost_cache_read`, `cost_input`, `cost_cache_write`, `cost_output` | 7 | every priced row: most rows |
| `lifetime_evidence` | 8 | almost every turn after a session's first on a provider that states no cache lifetime (OpenAI and others; never Anthropic): whether its unchanged prefix was still read after the gap |
| `cache_age_seconds` | 9 | every turn after a session's first on its model: most rows |
| `missed_tokens`, `missed_cost` | 9 | an expiry (`ttl_expired`) that gets a figure: Anthropic rows only today |
| `priced_model` | 10 | Azure rows of deployments declared in a Data Zone or with a model |
| `divergence_offset`, `divergence_span` | 11 | a change inside a system prompt or tool of 2 KB or more, located by the edge that saw both turns |
| `instructions_uncached_tokens`, `instructions_uncached_cost` | 12 | OpenAI Responses rows on GPT-6.2 and later whose top-level instructions were billed uncached beside a read prefix |
| `rebuild_overhang_tokens`, `rebuild_tokens`, `rebuild_cost`, `compaction_shrink_tokens`, `compaction_saving_cost`, `rebuild_basis` | 13 | a history edit's own row |
| `cache_markers_from` | 13 | rows recorded by the LiteLLM callback whose cache markers LiteLLM placed |
| `waited_on` | 14 | rows whose request (or Claude Code log) says what came in since the previous response |
| `team`, `org`, `project` | 15 | rows whose edge was told an owner: a LiteLLM proxy key's team, organization or project, or the `X-Prefixwise-Team`, `-Org` and `-Project` headers |
| `edge` | 15 | every row recorded since the upgrade |
| `cache_write_12h_tokens` | 16 | OpenAI rows whose usage splits its cache writes by retention (the Responses API) |
| `tag` | 17 | rows whose request had an `X-Prefixwise-Tag` header (or a log entry or copy with a `tag` field) |
| `ttft_ms` | 18 | streamed rows with a verdict whose first bytes the edge saw |

So a table needs every column of the first version, and each later column before the first row with a value for
it arrives. What happens to a row that names a column the table lacks depends on ClickHouse's
`input_format_skip_unknown_fields`, which the sink does not set (yours applies; on by default since ClickHouse
22.6). On, ClickHouse skips that key and stores the rest of the row: the column stays empty for that row, also
after you add it. Off, ClickHouse refuses the whole insert (error 117, "Unknown field found while parsing
JSONEachRow format"), which the sink treats as a permanent error: it drops the batch and counts it (`dropped`),
every row in it, also those that had no such value. Those rows are still in the ledger (`prefixwise export`).

To bring a table from any earlier version of the statement to schema 18:

```sql
ALTER TABLE prefixwise.entries
    ADD COLUMN IF NOT EXISTS cost_cache_read Nullable(Float64), ADD COLUMN IF NOT EXISTS cost_input Nullable(Float64),
    ADD COLUMN IF NOT EXISTS cost_cache_write Nullable(Float64), ADD COLUMN IF NOT EXISTS cost_output Nullable(Float64),
    ADD COLUMN IF NOT EXISTS lifetime_evidence Nullable(UInt8),
    ADD COLUMN IF NOT EXISTS cache_age_seconds Nullable(Float64), ADD COLUMN IF NOT EXISTS missed_tokens Nullable(Int64),
    ADD COLUMN IF NOT EXISTS missed_cost Nullable(Float64),
    ADD COLUMN IF NOT EXISTS priced_model Nullable(String),
    ADD COLUMN IF NOT EXISTS divergence_offset Nullable(Int64), ADD COLUMN IF NOT EXISTS divergence_span Nullable(Int64),
    ADD COLUMN IF NOT EXISTS instructions_uncached_tokens Nullable(Int64),
    ADD COLUMN IF NOT EXISTS instructions_uncached_cost Nullable(Float64),
    ADD COLUMN IF NOT EXISTS rebuild_overhang_tokens Nullable(Int64), ADD COLUMN IF NOT EXISTS rebuild_tokens Nullable(Int64),
    ADD COLUMN IF NOT EXISTS rebuild_cost Nullable(Float64), ADD COLUMN IF NOT EXISTS compaction_shrink_tokens Nullable(Int64),
    ADD COLUMN IF NOT EXISTS compaction_saving_cost Nullable(Float64), ADD COLUMN IF NOT EXISTS rebuild_basis Nullable(String),
    ADD COLUMN IF NOT EXISTS cache_markers_from Nullable(String),
    ADD COLUMN IF NOT EXISTS waited_on Nullable(String),
    ADD COLUMN IF NOT EXISTS team Nullable(String), ADD COLUMN IF NOT EXISTS org Nullable(String),
    ADD COLUMN IF NOT EXISTS project Nullable(String), ADD COLUMN IF NOT EXISTS edge Nullable(String),
    ADD COLUMN IF NOT EXISTS cache_write_12h_tokens Nullable(Int64),
    ADD COLUMN IF NOT EXISTS tag Nullable(String), ADD COLUMN IF NOT EXISTS ttft_ms Nullable(Int64);
```

The JSONL sink writes every key on every line, null when empty, except `priced_model`, `divergence_offset`,
`divergence_span`, `instructions_uncached_tokens`, `instructions_uncached_cost`, the rebuild columns of schema 13, `waited_on`, schema 15's `team`, `org`, `project` and `edge`, schema 16's `cache_write_12h_tokens`, schema 17's `tag`, and schema 18's `ttft_ms`, which are written only with a value. A sink of your own (a `LedgerSink` passed to `Ledger.add_sink`) still receives every field of the
entry, the later columns included as None when empty, so if it inserts into a table it must handle the newer
columns itself: add them to the table, or leave them out of its rows while they are None.

In the rows the JSONL and ClickHouse sinks write, `cause` is null on a failure row (`status` >= 400 or `error` set)
and booleans arrive as 0/1; a sink of your own gets the entry's Python values. A sink receives rows
from the moment it is configured; earlier rows are in the ledger (`prefixwise export`). A ClickHouse error that
names a permanent cause (a schema mismatch) drops the batch and is counted, while a busy server is retried.

## Baseline (`prefixwise export --baseline`)

`.prefixwise-baseline.json`, for `prefixwise check`'s monthly projection: per model, `turns_per_month`,
`eligible_turns_per_month` (turns with a previous turn to reuse: first turns and model switches are not eligible) and
`mean_reusable_tokens` (what an eligible turn read from the cache, or could have), scaled from the
ledger's span (`window_days`, at least one day) to 30 days. Counts and means only: no ids, no text. The
projection is `affected eligible turns / eligible turns in the run x eligible_turns_per_month x
mean_reusable_tokens x (the rate a miss pays above a hit per token)`, and is labelled an estimate.

## The score (`prefixwise check --json`)

How cache-friendly a run's prompts were, computed from the rows `check` judged (`prefixwise.check.Score`, #382), lower
is better. Not gated: the exit code does not depend on it. `score` holds:

- `avoidable_share`: the score, `avoidable_tokens / prompt_tokens` over the judged requests (token-weighted; the
  metric `avoidable_share` over the same rows). `null` with no prompt tokens.
- `hit_rate` (`cached_tokens / prompt_tokens`), `unexplained_share` (`unexplained_tokens / prompt_tokens`: uncached
  tokens of `unknown` rows, neither counted nor excused), and the counts: `requests`, `prompt_tokens`,
  `cached_tokens`, `avoidable_tokens`, `unexplained_tokens`.
- `not_counted`: the causes kept out by name (`evicted`, `routing_miss`, `ttl_expired`: the serving side's), and
  `not_counted_tokens`, their uncached tokens by cause.
- `mock`: the token counts are the mock's (every request 2,000 synthetic prompt tokens), so the score is the share of
  requests that missed avoidably.

`request_scores` has one entry per judged request: `scenario`, `turn`, `model`, `cause`, `prompt_tokens`,
`cached_tokens`, `avoidable_tokens` and `score` (`avoidable_tokens / prompt_tokens`; `null` with no prompt tokens).
Avoidable tokens are the ledger's (waste only, ALGORITHM.md section 5), and 0 on a cause in `not_counted` whatever the
row says.
