# Self-hosted engines: how Prefixwise names a miss behind vLLM, SGLang and LMCache

Design note, 2026-11-07. Facts about the engines were read from their source:
vllm-project/vllm at 8176238, sgl-project/sglang at a40b25a, LMCache/LMCache at bd9f0f4.
SGLang's KV events re-read the same day at the v0.5.23 release (297e54f) and main (278fd83),
which corrected an earlier conclusion (section "SGLang", below).

## The question

On a hosted API, a request whose prefix is unchanged but was not reused is usually a
**routing miss**: it went to a machine that did not hold the cache. Behind one
self-hosted engine there is one cache, so that explanation does not apply. What does?

## Candidate causes (one engine, prefix unchanged in the request, low `cached_tokens`)

| cause | mechanism | how common |
|---|---|---|
| **Eviction** | GPU KV memory full; LRU blocks freed | The usual one in long agent sessions; it is what offload tiers (LMCache, HiCache) exist to absorb |
| **Token-level divergence** | The request's messages are unchanged, but the chat template renders history differently (e.g. dropping earlier reasoning). The engine caches tokens, not JSON | Model-dependent. Usually changes only the tail, so most of the prefix still hits and Prefixwise already calls it a hit |
| **Data-parallel routing** | `--data-parallel-size > 1`: each rank has its own cache | Only in DP deployments |
| **Cache reset / restart** | `/reset_prefix_cache`, engine restart | Rare; an eviction in effect |

## What evidence can separate them

| source | what it gives | cost |
|---|---|---|
| `cached_tokens` in the response | Hit or miss, not why | Free; needs `--enable-prompt-tokens-details` (vLLM) or `--enable-cache-report` (SGLang) |
| Engine metrics (`/metrics`) | SGLang: `sglang:evicted_tokens_total`, engine-wide. vLLM: only a sampled histogram (`vllm:kv_block_idle_before_evict_seconds`, behind `--kv-cache-metrics`); no plain eviction counter | Polling; engine-wide only |
| KV events (`--kv-events-config`, ZMQ + msgpack) | `BlockStored` / `BlockRemoved` / `AllBlocksCleared`. **vLLM stamps the request's `session_id` on `BlockStored`**, so blocks can be attributed to sessions. SGLang (>= 0.5.20) stamps a body `session_id` too, on the blocks a request newly stores (section "SGLang") | A subscriber thread and two dependencies |
| SGLang `return_cached_tokens_details` | Per request: tokens served from device / host / storage (LMCache) | A request field; tiers, not causes |

Only attributed KV events can say "this session's blocks were removed" **and** the
converse, "this session's blocks are all still there, so it was not an eviction". Engine-wide
signals cannot do the second, and on a busy engine evictions happen all the time, so they
add little over inference.

## Decision

1. **`prefixwise serve --engine vllm|sglang`** declares one self-hosted engine. An
   unchanged-prefix miss is named `evicted`, and the evidence says it is **inferred** and
   names the look-alikes. No dependencies. (Without the flag Prefixwise assumes a hosted
   API and says `routing_miss`, which is wrong behind one engine.)
2. **`--kv-events` (vLLM)** turns the inference into evidence:
   - Prefixwise sends its session id in the request body and
     `vllm_xargs: {"kv_cache_report_mode": "full"}` (merged with the client's). By default
     vLLM reports only *newly stored* blocks; in `full` mode it also reports the blocks a
     request *reused* (`kv_cache_manager.py`), so the whole prefix chain of each request is
     known, tagged with the session.
   - Each block's position comes from its parent (`parent_block_hash`; vLLM reports reused
     blocks from block 0 with no parent, then new blocks chained onto them), so late or
     re-reported events cannot shift positions.
   - When a session's next request is sent, the blocks its **previous request** used are
     frozen as the chain to judge. Removals of those blocks are recorded from then
     until the response, so evictions while the request waits in vLLM's queue count.
   - At the response, `cached_tokens` says where the cache read stopped: block
     `cached_tokens // block_size` of the chain. **Only that block decides:**
     - removed: `evicted`, **confirmed** (the eviction is what cut the hit short)
     - still on the GPU: the engine held the block yet did not use it, so the request's
       tokens changed at that point. **Not an eviction**: `unknown`, with the two remaining
       explanations (token-level divergence, DP routing)
     - beyond the chain, or nothing known: the inference stands
   - **A positive claim needs one removal actually seen. The negative claim needs all of:**
     the stream caught up with the response (a batch stamped after it was read, or the
     socket was empty, within 50 ms), no message lost meanwhile, a full-attention-only
     model (on hybrid models the hit stops at the shortest group, so a sliding-window
     eviction can leave the full-attention block in place), one request in flight for the
     session, and vLLM reporting cached tokens. Otherwise: no claim, inference stands.
   - Hits are never examined, so they never wait for the stream.
   - Judging only the stop point is what makes it robust: output blocks a template never
     reuses, and older chains, get evicted routinely and cannot confirm anything.
   - Only full-attention block groups are tracked, keyed by (group, hash). On hybrid models,
     sliding-window blocks are freed routinely without breaking the prefix.
3. **LMCache, CPU offload and HiCache need nothing extra.** vLLM's `cached_tokens` includes
   tokens loaded from LMCache or its CPU offload (`PrefillStats`: local + external), and
   SGLang's includes host-tier hits. A prefix restored from host memory is a hit (`none`), never
   an eviction; when the GPU copies of blocks the read covered had been removed (`BlockRemoved`
   on the GPU medium), the hit carries the detail `host_restored`: served from a host or offload
   tier without recomputing prefill. Claimed only once the stream has shown the tier's own
   stores (a `BlockStored` on a CPU or storage medium, so a tier exists) and, on vLLM, when no
   other session stored a removed block while the request was in flight: another request
   sharing the prefix that recomputed it, or a preempted request recomputing its own, would
   look the same. Removals on the offload tiers' own media are ignored. Only with one cache:
   behind several, which cache served is unknown.

4. **`--kv-events` on SGLang** gives the same two verdicts, built differently because SGLang's
   events differ (section "SGLang").

Not built, on purpose: engine-wide eviction counting (weak evidence) and metrics polling
(engine-wide).

## SGLang

**Correction.** The first version of this note said SGLang's `session_id` is its stateful-session
handle and rejects ids it did not open. That is true of `session_params`. Since v0.5.20 a request
also takes a top-level `session_id`, documented as a "stable identity shared by requests in the
same session. Unlike session_params, this does not alter or reconstruct the prompt"
(`managers/io_struct.py`). The scheduler treats such a request as a normal one
(`scheduler.py`, `_handle_generate_request`), and the default cache (`UnifiedRadixCache`,
including HiCache and LMCache) passes it to `record_store`, which writes it on `BlockStored`.
Checked per release: 0.5.18 and 0.5.19 do not put it on events; 0.5.20 to 0.5.23 and main do.
Its only other effect is with `--enable-session-radix-cache` (off by default), where it pins a
session's cache; Prefixwise reads that flag from `/server_info` and then sends no session id.

**How SGLang's events differ from vLLM's, and what each changes:**

- **Only new blocks are reported.** `record_store` runs when a radix node is added, never for
  blocks a request reuses, and there is no `kv_cache_report_mode`. So Prefixwise keeps its own
  copy of the tree of GPU blocks (each stored run linked to its parent block) and finds a
  session's chain by walking up from the last block its previous request stored.
- **One block is one token by default** (`--page-size 1`). The copy is one dictionary entry per
  cached token pointing to its run, with each run's hashes in a packed array: about 80 bytes per
  token (measured), 80 MB per million. Past 2 million tokens Prefixwise forgets the tree and
  judges nothing, as on vLLM's cap.
- **Eviction removes leaves first.** On the GPU, SGLang evicts only device leaves
  (`evict_device_leaf`, `_delete_unbacked_device_leaf`, `_demote` emit `BlockRemoved`). A removal
  on a chain therefore also removed everything after it, so each run keeps one number, the
  first block removed, and the stop-point rule reads it. Node splits emit nothing and keep the
  hashes, so a split only means a later removal cuts a run in the middle.
- **No attention kind on events.** On sliding-window and Mamba models SGLang frees those layers
  from internal nodes without an event, so the cache read can stop at a block whose
  full-attention KV is still there. A removed block at the stop point still proves an eviction;
  "not an eviction" is claimed only with `--full-attention`. `/server_info` shows sliding-window
  capacity (`token_capacity_swa`), which turns the flag off; it has nothing for Mamba, hence the
  flag.
- **The same wire format.** `[topic, seq, msgpack [ts, events, attn_dp_rank]]` with sequence
  numbers, one port per DP rank.
- **A different publishing schedule.** SGLang publishes a step's events after it has sent that
  step's output (after a prefill result, every 40 decode steps, and when idle), so a response
  can reach Prefixwise before the removal that caused its miss, and an empty socket proves
  nothing. But events are queued in order, and a missed request stores its new blocks (tagged
  with its session) after every eviction made to admit it. So "not an eviction" waits, up to
  0.5 s, for the request's own store; without it there is no claim. The store must start
  exactly where the read stopped: the previous request's finish store can itself be published
  after its response, land in this request's window, and would otherwise pass for it.
- **Event hashes leave out `extra_key`** (`compute_node_event_hash_values`), so identical tokens
  sent with different `extra_key` values sit in two subtrees under the same hashes. A hash
  stored while already present marks both runs, and chains through them are not judged.
- **Blocks stored again** (another session, a HiCache load-back) before this request was sent
  count as present, as on vLLM; stored again after it was sent (by this request itself), they
  do not.

The rest is the vLLM design: freeze the previous request's chain when the next is sent, judge
only the block where the cache read stopped, make the negative claim only with no lost messages
and one request in flight. `AllBlocksCleared` (`/flush_cache`) and an engine restart count as
evictions.

**What `/server_info` gates.** Prefixwise sends a session id, and so judges anything, only when
`/server_info` (read with `PREFIXWISE_API_KEY`, since SGLang's `--api-key` protects it) shows
version >= 0.5.20, events published, no `--enable-session-radix-cache`, and one data-parallel
rank (SGLang routes requests across ranks without session affinity, and each rank has its own
cache and stream). It also sizes the block index from the cache capacity (`token_capacity` /
`page_size`, plus a quarter), so a large cache is not mistaken for missed removals, and a
sliding-window capacity turns "not an eviction" off. Chains kept for sessions are capped by the
sum of their lengths, 16 million tokens (oldest sessions dropped first); a prefix shared by many
sessions counts once per session there but is stored once, so memory stays under 8 bytes times
that. A session's window that is dropped while its request runs comes back marked mixed, so no
negative claim is built on it. Requests with `n > 1` are not
judged (the choices' stores would mix).

A second review found that the previous request's late store could pass for this request's
(fixed above), and that a window dropped mid-request lost its concurrency mark (fixed).
Independent review of this design found two ways to a wrong claim (the `extra_key` hash
collision; data-parallel ranks), the publishing schedule above, a crash on index overflow, and
unbounded memory and quadratic time on deep chains; all fixed as described, with tests.

**Shared limit, vLLM and SGLang:** a removal is counted from the previous request until the
response. If the cache read stopped because the tokens changed, and the engine then evicted that
same block while this request ran (it is not in use, so it can be evicted), the verdict reads
"confirmed eviction" although the eviction came after the miss. It needs a token change and an
eviction of exactly that block within one request's lifetime.

## Several KV caches (vLLM): data-parallel ranks, replicas behind a router

Each data-parallel rank, and each replica behind a router, has its own KV cache. A session whose turns land on
different caches misses although nothing about the request changed: a **routing miss**. One
engine's inference ("prefix unchanged but not reused, so evicted") is wrong there, so with more
than one cache known Prefixwise no longer infers an eviction; the events decide.

```bash
prefixwise serve --upstream http://vllm:8000 --engine vllm --kv-events auto       # every DP rank
prefixwise serve --upstream http://router:8080 --engine vllm \
    --kv-events tcp://replica-a:5557,tcp://replica-b:5557,tcp://replica-c:5557     # behind a router
```

- `auto` reads vLLM's `GET /kv_event_sources` (`{rank: KVEventsConfig}`, each rank's endpoint
  with its port already offset; `vllm/entrypoints/serve/instrumentator/basic.py`, Nov 2026) and
  subscribes to every rank. Those are bind addresses: one bound on all interfaces
  (`tcp://*:5558`) is reached at the upstream's host. Ranks are read once, at startup.
- **Which cache served a request needs no router support.** Prefixwise sends its session id,
  and vLLM, with `kv_cache_report_mode: "full"`, reports every block a request uses (reused or
  new) with that session, on the stream of the cache that ran it
  (`vllm/v1/core/kv_cache_manager.py`). The cache whose stream reported the session's blocks
  after the send served it; the one that reported them for the previous request served that.
  None of the routers reports this in its response by default (research, Nov 2026: only Dynamo
  with `nvext.extra_fields` and AIBrix with `target-pod` do).
- **What a router must do:** pass the request body's `session_id` and `vllm_xargs` through to
  vLLM (vLLM accepts both on `/v1/chat/completions`; `kv_cache_report_mode: "full"` can only
  be set through `vllm_xargs`). Checked against each router's source (main, Nov 2026):

  | router | passes both through? | how |
  |---|---|---|
  | llm-d router (EPP), and GAIE's lightweight EPP | **yes** | forwards the client's bytes; any rewrite (model, priority, P/D sidecar or coordinator) re-encodes the whole JSON object (tested) |
  | vLLM production-stack | **yes** | forwards the raw body; its rewrites (alias, priority, both P/D modes) keep every field. `--session-key session_id` makes its session routing key on the field Prefixwise already sends |
  | AIBrix gateway | **yes** | forwards the raw body; edits single keys in place (priority, P/D `max_tokens`/`stream`) |
  | SGLang model gateway, current (`smg-project/smg`) | **yes** | its typed request keeps unknown fields (tested) |
  | SGLang model gateway, the older copy in the sglang repo | **no** | re-serializes a typed request without unknown fields, in every mode (tested): no claim behind it |
  | NVIDIA Dynamo (`--engine dynamo`) | **`vllm_xargs` only** | its frontend refuses a body `session_id` (HTTP 400) and passes `vllm_xargs`; its vLLM worker hands vLLM the session it reads from headers (`x-dynamo-session-id`, then Claude Code's, Codex's `thread-id`, `x-session-id`, `x-session-affinity`; `lib/frontend/protocols/src/agents.rs`). Prefixwise joins on that session; with none, no claim, unless `--dynamo-session-header` (`PREFIXWISE_DYNAMO_SESSION_HEADER`), which pins sessions when Dynamo's session affinity is on. Live on Dynamo 1.7.1 with two real vLLM 0.33.0 workers (Colab L4): a session moved to the other worker confirmed as a routing miss 5/5, no false claim ([record](../experiments/e_dynamo/runs/2026-12-17-colab-l4-dynamo.md)) |

  Prefixwise never sends a session header itself (unless asked: `--dynamo-session-header`), and passes the client's routing keys through
  unchanged: `x-session-id` (llm-d, AIBrix, sgl-router's session-aware policy), `x-sgl-routing-key`
  (sgl-router's sticky policy), `x-smg-routing-key` and `x-smg-target-worker` (SGLang Model
  Gateway), `x-dynamo-session-id` (Dynamo; to a self-hosted engine also the other headers Dynamo routes and names a session by: Claude Code's `x-claude-code-*`, `x-session-affinity`, `x-dynamo-*`) and `x-data-parallel-rank` (vLLM and SGLang pin a rank
  by it). To a self-hosted engine (`--engine` set or detected), also `x-forwarded-for` and `cookie`,
  which the Gateway's consistent hashing falls back to when no routing key is sent; never to a
  hosted API. A router with its own header name (sgl-router `--session-id-header`), or the Gateway
  run with `--engine none`: `--pass-header NAME` or `PREFIXWISE_PASS_HEADERS`. Before 0.11.7 the
  routing keys were dropped: behind a router a session could land on any worker, and across joined
  data-parallel ranks a pinned session's misses were confirmed as routing misses Prefixwise had
  caused. `PREFIXWISE_API_KEY` replaces each client's `authorization`, which the Gateway also
  hashes: send a routing key, or leave it unset so each client's own key passes through.
- **Prefill/decode disaggregation:** the prefill and the decode worker both report a request's
  blocks, so with both listed no request can be attributed and nothing is claimed.
- **Verdicts at the response:**
  - the same cache served both turns: that cache's own verdict, as for one engine (evicted, or
    still resident: the token prefix changed);
  - another cache served this turn, it computed the block where its cache read stopped (it did
    not have it), and the cache that served the previous turn still holds **that same block**
    (same hash: vLLM's block hashes are comparable across replicas of one model by default):
    **`routing_miss`, confirmed** ("served by rank 1,
    while rank 0 ... still held the prefix"). The prefix was cached, on the other replica; route
    each session to one cache (the routers' session affinity: `x-session-id` for llm-d, the SGLang
    router and AIBrix, `x-dynamo-session-id` for Dynamo, `--session-key` for production-stack);
  - anything else: no engine claim (`unknown`, saying that an eviction and a request sent to
    another cache look the same). That covers a request no cache reported (shorter than a block),
    two caches reporting it, a block that differs where the read stopped (a prefix rendered
    differently, a side call of the same session served elsewhere), a previous cache that lost
    the block too, a stream behind or with lost messages, a hybrid model, and concurrent requests
    of one session. Each request is judged by its own reports, even when the next one was sent
    before it was judged (streaming).
- **Replicas that come and go (autoscaling):** `--kv-events dns+tcp://vllm-events.my-ns.svc.cluster.local:5557`
  follows every address the name resolves to, each one cache at that port, and looks the name up
  again every `PREFIXWISE_KV_DNS_SECONDS` (10). A Kubernetes headless Service (`clusterIP: None`)
  over the vLLM pods gives one address per ready pod. Fixed `tcp://` entries may sit beside it and
  are never removed. Rules: a request in flight while a replica joins or leaves gets no claim; a
  replica that appeared counts once its stream connects, and until then no request is judged from
  events (`/engine` `joining` above 0), for at most 30 seconds: a pod whose events port never answers
  (blocked, or the wrong port) then moves to `stalled`, and the others are judged without it (its own
  turns, and the turn after, get no claim); a failed lookup keeps what was found; a pod IP reused by a new pod
  starts empty. With a DNS name the upstream is always judged as several caches, even while one
  replica is up. vLLM only, one stream per pod (data-parallel ranks inside a pod are not followed).
  Each pod's vLLM must bind its events on a wildcard (`"endpoint": "tcp://*:5557"`): vLLM binds only
  endpoints with `*` (or `::`, `ipc://`, `inproc://`) and *connects* to any other address, so a pod
  given its own IP there publishes to nobody, and `/engine` shows it never connected.
- **A replica that goes away** (crashed, replaced, scaled down): the subscriber sees its
  connection drop, forgets what that replica held, and claims nothing across the gap, so a
  failover is never reported as a routing miss.
- **List every replica.** One `--kv-events` stream behind a router with more replicas is judged as one
  engine: a turn sent to an unwatched replica comes out as still resident (the prefix changed), not as a
  routing miss. With two or more listed, a replica left out only costs claims: its turns, and the turn
  after, get none (`tests/test_engine_fleet.py`).
- **A Prefixwise in every pod** (the vLLM middleware, or a sidecar `serve`) sending to one shared collector:
  give each pod all replicas' events (`PREFIXWISE_KV_EVENTS=dns+tcp://...`), so a turn that lands on another
  pod is a confirmed routing miss (5 of 5 in a two-pod test). A pod watching only its
  own engine cannot see the cache that served the turn before; since any edge with a collector is judged as
  several caches, such a turn is `unknown`, not an inferred eviction.
  A pod that scales up starts its Prefixwise with no history: a session whose previous turn was served
  before that pod existed comes out `unknown` there, not `routing_miss`. One Prefixwise in front of the
  engine Service has no such gap (Kubernetes test: 9 of 9 routing misses confirmed in front, 3 of 10 by
  sidecars, the other 7 `unknown`, none wrong).
- One subscriber thread per cache; `/metrics` sums their counters, and `GET /engine` lists each
  cache. A hit adds no wait; otherwise all streams share one catch-up deadline.

## SGLang with several data-parallel ranks

Each rank (`--dp-size N`, or attention data parallelism, `--attn-dp-size N`) has its own radix
cache and its own KV-event publisher at `endpoint_port_base + rank`, every batch stamped with the
rank (`sglang/srt/disaggregation/kv_events.py`, Nov 2026).

```bash
python -m sglang.launch_server --model-path MODEL --dp-size 2 --enable-cache-report \
  --kv-events-config '{"publisher": "zmq", "endpoint": "tcp://*:5557"}'      # ranks on 5557, 5558
prefixwise serve --upstream http://127.0.0.1:30000 --engine sglang --kv-events auto --full-attention
```

`--kv-events auto` reads `/server_info` (`kv_events`: `endpoint_host`, `endpoint_port_base`,
`dp_size`) and follows every rank; a batch carrying another rank's stamp is counted
(`wrong_rank`, also in `/metrics`) and stops claims, so crossed endpoints cannot mislead it. The
endpoint must be bound on all interfaces (`tcp://*:PORT`): with a named host SGLang connects out
instead of listening, and Prefixwise says so. One endpoint given for a server with several ranks:
Prefixwise says to use `auto`. With several ranks known, an eviction is never just inferred.
**Routing misses need `--full-attention`** (the model has no sliding-window or Mamba layers):
SGLang frees those layers without an event, so otherwise a block that looks resident proves
nothing, and no routing miss is claimed.

What differs from vLLM, and how the join handles it:

- **Only new blocks are reported.** A rank that reused a request's whole prefix stores only what
  it computed, from exactly where its read stopped. So the rank that served a request is the
  one whose stream stored the session's blocks **starting at that position**. The previous
  turn's finish store (generated tokens, published after its response, sometimes after the next
  turn was sent) starts where that turn's prompt ended, usually elsewhere; when it starts at the
  same position, two ranks match and nothing is claimed.
- **Stores can follow the response.** A prompt's store is published after the step that
  produced the first output; the join waits for it (`barrier_seconds`, default 0.5 s) before
  deciding, and claims nothing if it does not come. It waits only when a claim is possible (one
  rank served the previous turn), so a session's first turn costs nothing.
- **Block identity is exact.** SGLang's block hashes are SHA-256 over the tokens, chained, with
  no per-process seed, so the same prefix has the same hash on every rank. A routing miss is
  confirmed only when the rank that served the previous turn still holds the very block (same
  hash, same position) that the serving rank had to compute. SGLang leaves a request's
  `extra_key` out of those hashes, so a changed `extra_key` is judged first, as a parameter
  change (`param_rendered`).
- **Refused:** prefill/decode disaggregation (the prefill rank is chosen per request, and
  prefill and decode keep separate caches), ranks across several nodes (`/server_info`
  advertises one event host), and `--enable-session-radix-cache` (as for one rank). Prefixes
  restored from HiCache's host tier are stored without a session; they count in
  `cached_tokens`, so they are hits or move the stop point, never misattributed.
- Tested with SGLang's wire format over real ZMQ sockets (two ranks on consecutive ports,
  discovered from a stub `/server_info`); **not yet run live** (a single L4 runs one rank).

## Failure modes, and what the code does about them

- **Lost event messages** (ZMQ PUB drops under backpressure): a missed `BlockRemoved` would
  make a session look resident. Gaps in the sequence number are counted; after any gap or
  undecodable message, Prefixwise stops claiming "not an eviction" and falls back to inference.
- **Engine restart:** the sequence number restarts; Prefixwise treats that as a cleared cache.
- **Late subscription / tight loops:** if a session's previous request reported no blocks
  (Prefixwise subscribed later, or the next request followed within milliseconds), there is
  nothing to judge and the inference stands. Never a false claim.
- **Several replicas or DP ranks:** each has its own cache and stream. See
  [Several KV caches](#several-kv-caches-vllm-data-parallel-ranks-replicas-behind-a-router) below
  (vLLM) and [SGLang with several data-parallel ranks](#sglang-with-several-data-parallel-ranks).
- **Memory:** the set of live blocks is bounded by the engine's GPU capacity (entries leave on
  `BlockRemoved`). Past a hard cap of 1,000,000 (removals must have been missed) Prefixwise
  forgets the saved chains rather than read every block as removed.
- **Clocks:** catching up compares the engine's batch timestamps with the proxy's clock, after
  correcting for the offset between them (learned from the batches), so an engine on another
  host with a skewed clock cannot make a stale stream look current.
- **Failed requests** (upstream error, cut-off stream) release their check, so they do not make
  the session look like it has concurrent requests.
  Per session only the head of the previous request's chain is kept (4,096 blocks: the head
  is what decides a low cache read), for at most 1,000 sessions.

- **Concurrent requests in one session** share a window, so a chain can mix two branches:
  detected, and those requests get no claim.

Four rounds of independent review shaped this. The first version judged any removed block a
session ever held (stale chains, output blocks), ignored hybrid models, raced the event
stream, and mismatched session ids on retries; the second judged at send time and missed
evictions while a request waits in vLLM's queue; the third found hybrid models, a busy
engine and concurrent requests could still produce a false "not an eviction", and that
arrival order could shift positions; the fourth found only rare cases (cap overflow, clock
skew, failed requests), fixed above. The rules above answer all of them.

## How it is validated

- `tests/test_engine_join.py` encodes events with vLLM's own struct definitions and sends
  them over a real ZMQ socket: confirmed eviction, blocks still resident, offload-restored
  hit, queue-time eviction, output blocks and older chains, hybrid groups, duplicates,
  malformed payload, restart, lost messages.
- `experiments/e_evict`, **run live 2026-11-07** (Colab L4, Qwen3-4B; vLLM 0.33.0, LMCache 0.5.7,
  SGLang 0.5.23): all eight runs as expected. vLLM eviction named 5/5, confirmed from KV
  events ("211 of the previous request's KV blocks removed"); LMCache and HiCache restores
  (98-99% of the prefix) counted as hits 5/5; E1-open 120/120 on vLLM + LMCache and on SGLang.
  Record: `experiments/e_evict/runs/2026-11-07-colab-l4.md`.
- `tests/test_sglang_events.py` does the same with SGLang's structs (v0.5.23): confirmed and
  ruled-out evictions, a prefix stored by another session, split nodes, paged blocks, host-tier
  events, cache flush, restart, concurrency, lost messages, overflow, and the `/server_info`
  checks. **Live:** E-evict on SGLang 0.5.23 with KV events, Qwen3-4B on an L4: `evicted`, confirmed, 5 of
  5, with no lost messages; E1-open still 120/120 with session ids sent
  (`experiments/e_evict/runs/2026-11-07-colab-l4-sglang-events.md`).
- **`host_restored`, live 2026-11-08** (Prefixwise 0.9.0, same flood): vLLM 0.33.0 + LMCache
  0.5.7 and SGLang 0.5.23 + HiCache, each with KV events, 5 of 5 restored hits named `none` with
  the detail `host_restored`, `offload_tier_seen` true on both streams, 0 lost messages
  (`experiments/e_evict/runs/2026-11-08-colab-l4-host-restored.md`).
- **The middleware, live 2026-11-08:** `vllm serve --middleware prefixwise.PrefixwiseMiddleware`
  on vLLM 0.33.0 with the same flood: `evicted`, confirmed, 5 of 5 with the proxy's block counts,
  KV events discovered from the engine client, verdict headers on the response
  (`experiments/e_evict/runs/2026-11-08-colab-l4-middleware.md`).
- `tests/test_engine_fleet.py`: several caches, each verdict and each no-claim case (a prefix
  rendered differently, a side call served elsewhere, the next request sent before this one was
  judged, a stream behind, two caches reporting one request, a replica that went away), over
  real ZMQ sockets too, plus `--kv-events auto` against a stub `/kv_event_sources`.
  **Live:** `experiments/e_route` on two vLLM 0.33.0 replicas (Qwen3-1.7B, one L4) behind a
  router that never says which replica it used: routing misses confirmed 5/5 when it
  alternates, 5/5 hits when it is sticky, no false claim
  (`experiments/e_route/runs/2026-11-08-colab-l4.md`). Not yet run live: data-parallel ranks
  inside one server (`auto`), real routers.
- **Token-level divergence, live** (`experiments/e_template`, Colab L4, Qwen3-4B; vLLM 0.33.0 and
  SGLang 0.5.23 with KV events, opencode and Claude Code against vLLM through `prefixwise run`;
  [record](../experiments/e_template/runs/2026-11-09-colab-l4-rerun.md)): "not an eviction" in **0 of 50**
  harness turns and **0 of 8** agent requests. Qwen3's template drops reasoning from history, so 47 of
  50 turns reused the previous *prompt* and recomputed the previous *output* (25% of prompt tokens on
  vLLM, 36% on SGLang): a stable prefix and a tail Prefixwise never expected back: `none`, now with the
  detail `output_rerendered` where the previous answer was at least 160 tokens (29 of the 47; added
  from this run, engines only). SGLang's page size of 1 gives the exact shortfall
  of a full read: 0 tokens, or the 4-token `<think>` stub when thinking is off. On three more templates
  ([record](../experiments/e_template/runs/2026-11-09-colab-l4-models.md)): a DeepSeek-R1 distill
  recomputes the previous answer on 25 of 25 turns (57% of prompt tokens, all named `output_rerendered`);
  Qwen2.5 keeps history as generated and reused it in full, no detail; Llama 3.2's template does the same
  (template alone: vLLM did not fit it on the L4). The one template
  clause found that divides a prefix is Llama 3.x's date line in the system header: every session's
  prefix is recomputed once a day at the server's midnight, with no change in the request. Open: a
  run across that midnight.

## Eviction blame: what evictions cost, and what would recover it

Record the engine's KV-event stream while traffic runs, then read it:

```bash
prefixwise record-kv tcp://127.0.0.1:5557 kv.jsonl --seconds 3600   # beside the engine; hashes and counts only
prefixwise evictions kv.jsonl
```

It says how many prompt tokens the engine computed and how many of them it computed again because it had
evicted them; how soon evicted blocks were needed again; which sessions' requests did the evicting (each
removal is charged to the session whose blocks the engine stored next: by order, since the events name no
request); how much of the evictions hit prefixes several sessions share; and what an offload tier keeping
evicted blocks for 30 s to 10 min would have caught, with the space it needs. That last part is a prediction:
restoring from CPU memory costs time, so measure it (HiCache, LMCache) before relying on it.

On the AgentX traces under memory pressure (SGLang 0.5.23, 200K KV tokens, 4 sessions at a time, 2026-12-20):
87% of the tokens computed were computed again after an eviction, needed again a median 47 s later, with no
session dominating; keeping evicted blocks 120 s (about 292K tokens of space) would have caught 85% of it
([record](../experiments/e_evict/runs/2026-12-20-agentx-sglang-eviction-blame.md)). On SGLang, which reports only
the blocks a request newly stores, the share of evictions that hit prefixes several sessions share is not
measurable and is left out; vLLM in the "full" report mode that Prefixwise asks for reports it. The same run on vLLM
0.33.0 gave the same answer within a few points (87%, median 50 s, a 120 s tier catching 86%; 2% of evictions
hit shared prefixes) in 2 min 52 s and 104 MB for a 2.46 GB recording
([record](../experiments/e_evict/runs/2026-12-20-agentx-vllm-eviction-blame.md)). Tested live (E8): SGLang
with a 300K-token HiCache host pool on the same traffic served 78% from cache instead of 37%, and cut the tokens
evicted turns computed by 78% on the same work, against the 85% predicted; restored turns still waited for
their first token far longer than GPU hits ([record](../experiments/e_evict/runs/2026-12-20-agentx-sglang-hicache-e8.md)).
