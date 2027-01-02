# prefixwise-edge

The Prefixwise **edge** for gateways written in Rust: in the gateway's own process, it fingerprints the request the
gateway sent to an LLM provider (hashes of its blocks, never the text), exactly as the Python edge does.

It builds the **turn record** the Python edge builds for the same request, response and clock, byte for byte, and
sends it to a `prefixwise collect` server in the background. Prompt text never leaves the gateway's process, and
nothing in the request path waits. Not published to crates.io (see [Publishing](#publishing)).


> **In process, with a measured cost.** This crate fingerprints in the gateway's own process, on threads of its
> own. Measured in Nasiko's LLM Router on pinned cores (2026-12-12): with its threads on a core of their own,
> sequential latency was within run-to-run noise, but throughput at saturation fell 6% and 15.5% in two runs (stock
> varied by 5%); with its threads on the router's own core, 60%. A gateway that must not do Prefixwise's work at
> all sends a copy of each call to a collector beside it instead: `rust/prefixwise-copy` (a handoff and a
> background post; the GUIDE's "Gateways in Rust").

## This crate or the copy intake

Two ways for a Rust gateway to use Prefixwise give the same verdicts:

| | This crate | The copy intake (`POST /api/v1/copies` on `prefixwise collect`) |
|---|---|---|
| Prompt and response text | Never leaves the gateway's process: hashes, counts and usage are sent | Sent to the collector with each copy, held in its memory until judged |
| In the gateway | This crate around the provider call (CPU for hashing, off the async runtime) | One background POST per call |
| What is judged | What this README lists as ported | Everything the proxy judges (message threads beyond one request, Gemini) |
| At volume | A few kB per turn, fingerprinted across the gateways | Every prompt and response to one collector (one judging thread; at most 1,000 copies and 256 MB held) |

Use this crate when prompts must not leave the gateway, or at a volume where sending them all would cost too much;
otherwise the intake is simpler ([GUIDE](https://github.com/tejachavali/prefixwise/blob/main/docs/GUIDE.md)).

Not on crates.io yet; from this repository:

```toml
prefixwise-edge = { git = "https://github.com/tejachavali/prefixwise", features = ["tower"] }
```

## Where it goes: around the provider call

A router translates bodies (an OpenAI request in, an Anthropic request out), places or moves cache markers and picks
the model. The provider's cache sees only what the router sends upstream, so that is what the edge must fingerprint:

```text
client ──> axum route ──> router logic (translate, pick provider) ──> [EdgeLayer] ──> provider client ──> API
           (not here: the inbound body is not what the provider caches)   ^ here: the body as sent upstream
```

### With tower (feature `tower`)

```rust
use std::{sync::Arc, time::Duration};
use bytes::Bytes;
use prefixwise_edge::layer::{EdgeLayer, Identity};
use prefixwise_edge::{Edge, Recorder, SenderConfig};
use tower::{service_fn, Layer, Service, ServiceExt};

// Once per process (no tokio runtime needed: the edge has threads of its own):
let edge = Arc::new(Edge::spawn(Recorder::new(Some(key), "my-router/1.4.0"), SenderConfig::new(collector_url))?);

// The provider client, as a service: a whole request body in, any streaming body out (here reqwest's).
let client = reqwest::Client::new();
let provider = service_fn(move |req: http::Request<Bytes>| {
    let client = client.clone();
    async move {
        let resp = client.execute(reqwest::Request::try_from(req)?).await?;
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(http::Response::<reqwest::Body>::from(resp))
    }
});
let mut provider = EdgeLayer::new(edge.clone()).layer(provider);

// Per request: what the router knows and the provider is not sent rides in an extension, not a header.
req.extensions_mut().insert(Identity::default()
    .with("x-prefixwise-session-id", &conversation)
    .with("x-prefixwise-team", &team));
let resp = provider.ready().await?.call(req).await?;  // the answer streams through as it comes
// ... hand resp's body to the client (axum: `Body::new(resp.into_body())`)

// At shutdown:
edge.close(Duration::from_secs(5)).await;           // records what is queued, sends it
```

The layer wraps a service that takes `http::Request<Bytes>` (a router has the provider's body in hand before it
sends it) and answers with any `http::Response<B>`, `B: http_body::Body<Data = Bytes>` (`reqwest::Body`, axum's
`Body`). The answer passes through chunk by chunk, so a streamed answer still streams. On the request path the
layer keeps the request's `Bytes` (a reference, not a copy), a copy of its headers, each chunk (a reference), and
queues two short notes for the edge (sent, answer began); the JSON and the stream's events are
read on the edge's builder thread once the answer has ended. An answer dropped before its end (the client left) is
recorded as `client_disconnected` (status 499) unless what arrived was already whole, as the Python edge records it;
so is a call dropped before the provider answered.

The API is told by the path: `.../v1/messages` (or exactly `/messages`), `.../chat/completions`, `.../responses`.
Other calls pass through unrecorded. The credential's workspace comes from the request's own `x-api-key` /
`authorization` header (only a 12-hex digest of it is kept).

The layer also tells the edge when each call was sent and when its answer began, so a turn's record says what the
edge's other calls say about it, as the Python edge's does: a call sent while another with the same model, tools
and system prompt was still waiting for its answer (`fanout_age`: `sent_before_cache_written`), another session's
call that wrote that prefix (`shared_age`: `shared_prefix_not_reused`), and another session's that differed from it
only in a date or an id in the system prompt (`volatile_shared_*`: `volatile_prefix_at_start`). The edge remembers
this for its own process, as each Python edge does for its own: a fleet of gateway replicas judges each replica's
calls against that replica's.

### Without tower

(A fragment: `Edge`, `StreamReader`, `Turn`, `Request`, `Response`, `Provider`, `Api`, `unix_seconds` and `random_uuid` from this crate.)

```rust
let edge = Edge::spawn(Recorder::new(Some(key), "my-router/1.4.0"), SenderConfig::new(collector_url))?;

// A streamed answer, as it is relayed:
let mut reader = StreamReader::new(Provider::Anthropic, Api::Chat);
reader.feed(&chunk);                                // each chunk, any split
let response = reader.finish(status);               // or Response::new(status, json_body) when not streamed

let turn = Turn::new(Provider::Anthropic, Api::Chat, sent_body, response, sent_at, unix_seconds(SystemTime::now()))
    .header("x-api-key", &provider_key)
    .header("x-prefixwise-session-id", &conversation);
// turn.first_byte_ms = Some(ms);                   // a stream's time to its first bytes, if you measure it
edge.record(turn);                                  // never blocks; false (and counted) when its queue is full
```

`sent_body` (and a non-streamed `json_body`) is the bytes the gateway sent (`bytes::Bytes`, shared rather than
copied, or a `Vec<u8>`), its own `serde_json::Value`, or this crate's `json::Value`. It is kept as given and read on
the edge's thread, never on the request path. A `serde_json::Value` is read as `serde_json::to_vec` writes it, which
is what `reqwest`'s `.json()` sends.

For a streamed answer, set `turn.first_byte_ms` (milliseconds from the send to the answer's first bytes) and the
row records its time to first token, to set cache hits beside misses (`EdgeLayer` measures it itself).

**Hand in bytes.** The request body as the `Bytes` the gateway sends (`.body(sent.clone())`), and the answer as the
`Bytes` it read (`resp.bytes().await?`, then `.clone()` before the gateway parses it): a `Bytes` clone is a reference
count, so the request path does no work that grows with the body. A `serde_json::Value` handed in has to be cloned
by the gateway first, which does.

Optionally, for the facts one turn's record holds about the edge's other calls (above, under tower), say when the
request went out and when its answer began; the turn then carries the same request id:

```rust
let id = random_uuid();
let sent = bytes::Bytes::from(serde_json::to_vec(&body)?);   // what is sent: .body(sent.clone()) to the provider
edge.sent(Request::new(Provider::Anthropic, Api::Chat, sent.clone(), sent_at, &id)   // (a Bytes clone: no copy)
    .header("x-api-key", &provider_key)
    .header("x-prefixwise-session-id", &conversation));
// ... the provider's status and headers came back:
edge.started(&id);
// ... and when the answer ended, the turn as above, with turn.request_id = Some(id).
```

Without `sent`, a turn is judged as of when it completed, as Prefixwise's after-the-fact recorders
(`prefixwise.wrap`, the LiteLLM callback) judge theirs: other sessions' writes and prefixes still count (their ages
measured to its end), but it was never in flight for others, so it sets no other turn's `fanout_age`. The facts of
a request sent and not yet built are held until its turn is built (10,000 at most, the oldest going first; a turn
whose facts went is judged as of when it completed).

When `sent` was called with the body as bytes, the turn's build takes what `sent` read (the body and headers) rather
than reading the body again, within 64 MiB of bodies held; so `sent` must be given the turn's own request and
headers.

`Recorder::build` gives the record in hand instead, on the calling thread.

### Beside the gateway, never in its way

The request path only hands off. `Edge::record`, `sent` and `started` (and the tower layer) move the turn into a
bounded queue with `try_send` and return: no lock, no parsing, no copy of a body; a full queue drops the turn and
counts it. A test (`tests/handoff_alloc.rs`) counts the allocations of 100 handoffs of 1 kB bodies and of 1 MB
bodies: 216 bytes each in both (the turn's box). `cargo run --release --example handoff` times it: on a 4-core
cloud VM, 10 kB and 185 kB bodies at 2,000 turns a second, about 270 ns at the median and 1 to 2 µs at the 99th
percentile.

The work happens on the edge's own threads, outside the gateway's tokio runtime:

- **Builders** (`Options::builders`, default 1): fingerprint the turns (hashing and masking the whole prompt, about
  1 ms for a 10 kB turn). A request's `sent`, `started` and turn go to one builder (by request id).
- **The sender**: a thread with a one-thread tokio runtime of its own, posting records to the collector
  (`Options::own_runtime`; turned off, it runs on the runtime current when the edge is spawned, as before).

The queue holds 1,024 turns (`Options::queue`) and 256 MiB of bodies (`Limits`). Under pressure the edge sheds its
own work: past `Options::shed_from` of a builder's queue (default half), it records a share of turns with their
cheap facts only (usage, timing, model, labels; no fingerprints), a share that rises from 0 at the mark to every
turn when the queue is full. Each such record carries the share (`shed`), and the collector writes it as a row with
its tokens and cost and no verdict ("not judged: shed under load"; collector 0.17 or later). The optional `sent`
work is skipped first. A shed turn's session comes from its headers only (one only the body names is `default`).
`Edge::work()` counts turns built, shed and dropped.

To keep the edge off the gateway's cores, or below its priority, `Options::on_thread_start` is called on each of
the edge's threads as it starts, with its name (`prefixwise-edge-build-0`, `prefixwise-edge-send`). This crate
makes no OS calls of its own; the gateway uses what it already has, for example:

```rust
let options = Options {
    builders: 2,
    on_thread_start: Some(Arc::new(|_name: &str| {
        // Linux: a lower priority for this thread (libc), and cores the gateway does not use (core_affinity).
        unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, 10) };
        core_affinity::set_for_current(core_affinity::CoreId { id: 3 });
    })),
    ..Options::default()
};
let edge = Edge::spawn_with(recorder, SenderConfig::new(collector_url), options)?;
```

Or put the whole gateway process and its edge threads on separate cores with `taskset` / cgroups: the edge's
threads are named, so `ps -L` and `/proc/<pid>/task/*/comm` find them.

When even that is too close, run the edge out of process: the copy intake (`docs/GUIDE.md`) takes a background
copy of each call from the gateway, and a collector on another host does all of the work.

A thread that panics while building a record (a bug in this crate) is caught, and the turn counted as dropped; the
thread goes on. Not in a gateway built with `panic = "abort"`, where any panic ends the process.

### Limits

As the Python edge's defaults (`Limits`, `Edge::spawn_with_limits`, or `Options::limits`): a request body or an answer over 32 MiB is not
recorded (the Python proxy passes such a body through unexamined), and turns wait to be built only while their
bodies come to 256 MiB or less. Past either, the turn is dropped and counted (`SenderStats::dropped`), never waited
for; the answer still reaches the client whole. Bytes are counted where they are known without work on the request
path (bodies handed in as bytes, and every call the tower layer sees); a body handed in as a `serde_json::Value` is
measured on the edge's thread.

### TLS to the collector

This crate turns on none of `reqwest`'s TLS features: they add root certificates to every `reqwest` client in the
gateway's build, so a gateway that trusts only its own CA (or pinned roots) would come to trust the public ones in
its own provider calls. So:

- `SenderConfig::new(url).client(gateway_client)` sends with the gateway's own `reqwest::Client`, with its roots,
  proxies and the rest (give it one that does not follow redirects). This is also how to reach a collector behind a
  private CA.
- Or turn on this crate's `rustls-tls` feature for a client of its own with the webpki (Mozilla) roots.
- Without either, the sender reaches an `http://` collector only (in the same cluster, or through a sidecar).

`host-check/` fails if this crate turns on a TLS feature of `reqwest`, or a `serde_json` feature, in a host's build.

### The example

```bash
cargo run --example router --features tower -- <provider base URL> <collector URL> <turns.json>
```

`examples/router.rs` is a provider call through reqwest under `EdgeLayer`, driving a scripted conversation, and
closing the edge on every exit so what was recorded is sent.

## End to end

```bash
python rust/prefixwise-edge/e2e.py      # from the repository root, with `pip install -e .` and cargo
```

It starts a scripted Anthropic provider, a collector (`prefixwise collect`) behind a tee that keeps every record it
is sent, and a Python edge (`prefixwise serve --collector`). One 11-turn conversation is sent three times, each in
its own session: through the Python edge, through the example router (this crate's layer around reqwest), and
alternating between the two, so that the collector compares Rust records with Python ones. It passes when every
turn gets the cause it is built to produce in all three sessions (a first write, hits across a tool call and a
moved marker, a volatile timestamp, a tool added, an edited earlier message, a routing miss, a streamed hit with
non-ASCII and NFD text, an image, a changed `tool_choice`, an upstream error), the three sessions' ledger rows are
the same, and the two edges' records of each turn are the same field by field (apart from the session, the
request id, the edge's name, the clock and segment digests, whose salt each process makes for itself, and the
seconds between two of an edge's calls, of which only whether there is one is compared). Then another session sends
the first turn again through each edge: both rows must name `shared_prefix_not_reused`, which needs the edge to
remember the first session's write. Given another HMAC key on the Rust side only, it fails; with the edge's memory of
other calls switched off, it fails.

## Byte for byte with the Python edge

The Python edge is the reference. `tools/edge_fixtures.py` (repository root) runs request shapes through it with a
fixed key, salt and clock and saves what it built, byte for byte, as
[conformance fixtures](https://github.com/tejachavali/prefixwise/blob/main/tests/edge_fixtures/README.md). `cargo test` replays every fixture through this crate
and compares: the blocks extracted from each request, each block's four hashes (`raw`, `canonical`, `masked`,
`unspaced`), its size, its volatile kinds, its segment digests and its `head`, and the record's wire bytes as the Python edge
sends them (`json.dumps(record.to_dict())`). Sequence fixtures (`tests/edge_fixtures/sequences`) run several turns
through one Python edge, with the order each was sent, began answering and ended, and this crate must record each
turn the same: calls that overlap, other sessions' writes, prefixes that differ only in a date or an id, a failed
call, one never answered (forgotten after 60 seconds), and calls recorded only when they end.

```rust
use prefixwise_edge::{fingerprint_request, Fingerprinter, Provider, SegmentSalt};

let fp = Fingerprinter::new(Some(b"per-install key"), SegmentSalt::random());
let body = prefixwise_edge::json::from_slice(&sent_body)?;    // the bytes sent
for block in fingerprint_request(&fp, Provider::Anthropic, &body) {
    println!("{} {} {}", block.role, block.canonical, block.byte_length); // hashes and sizes only
}
```

What makes that hold:

- **JSON as Python writes it** (`pyjson.rs`): key order (as sent, or sorted by code point), Python's separators,
  `ensure_ascii`, and numbers as Python reads and writes them (an integer keeps every digit; a float is written as
  `repr` writes it: `1e+16`, `1e-05`, `100.0`).
- **JSON as Python reads it** (`json.rs`): the crate reads JSON itself, keeping each object's keys in the order
  they were sent and each number as written (an integer keeps every digit), as `json.loads` does. It does not use
  `serde_json`'s `preserve_order` or `arbitrary_precision` features: Cargo turns a feature on for every crate in a
  build that uses the same `serde_json`, so with them a gateway that added this crate would send its own JSON in
  another key order and read numbers another way. (Found running the crate inside Nasiko's router: its requests'
  keys went from sorted to insertion order.) `host-check/` is a crate that depends on this one and fails if a
  host's `serde_json` gains either feature. A body can be handed in as the bytes sent (`json::from_slice`) or as the
  gateway's own `serde_json::Value`, which is written with `serde_json::to_vec` (what `reqwest`'s `.json()` sends)
  and read back: the order the gateway's `serde_json` writes is the order the provider received.
- **The volatile masks** (`masks.rs`): each of Python's patterns ported one by one, with Python's word characters
  (`\w` is a letter, a number or `_`; the regex crate's also takes combining marks) and Python's word boundaries.
  `fancy-regex` rather than the `regex` crate: the patterns use lookbehind and lookahead (`(?<!\d)`, a word
  boundary on Python's `\w`), which `regex` does not have, and rewriting each pattern without them would be a second
  design to keep equal to the first. `fancy-regex` backtracks as Python's `re` does; its backtrack limit is turned
  off, because the default limit, counted over a whole search, made the date pattern stop matching about 85 kB into
  a block with no error (a conformance fixture holds that case).
  The backtracking engine never runs across the whole text: for each pattern, the same pattern without its
  lookarounds (on `regex-automata`, no backtracking) finds where a match may start, and the exact pattern is tried
  only there, anchored, on the text up to one character past the longest lookaround-free match from there (no exact
  match ends later, and these lookarounds read at most one character past a match). A test compares every pattern
  with a full scan on thousands of generated texts.
- **NFC** for canonical hashes (`unicode-normalization`), HMAC-SHA256 with the per-install key (`hmac`, `sha2`).

## What is ported, and what is not

| | |
|---|---|
| Anthropic Messages | blocks in prefix order (tools, system, messages), cache markers removed (a `cache_control` inside a schema or a tool call's input is content and stays), a string and a block of only `type` and `text` as one form, thinking dropped on the models that drop it |
| OpenAI Chat Completions, Responses | tools, the leading system and developer messages (or `instructions`), the conversation; a function call's output as a tool result |
| Hashes | all four, keyed with the per-install key when set; volatile kinds; segment digests of large system and tool blocks (keyed with a random per-process salt, never sent); where the cache entry ends inside a message (`head:`, on the message whose last marker sits on a content block before its last one); Anthropic Resumable Messages, the paused turn's assistant message of a request sent with a resumption token (`paused:`) and the newest assistant message's cuts after each of its last 8 content blocks but the last (`cuts:`, on a request with a `resumption` object); where the first volatile value, first date or time and first id sit in a system block, in thousandths of its length (`first_at:`) |
| The record | a response Python cannot read (a usage value its `int()` refuses, a usage or payload that is not an object) recorded as `not_recorded`, as the Python edge records it; the request facts (prefix keys, positions and breakpoints, per-message digests, cache key, wait tool, what the turn waited on, a resumption token sent before `messages`), parameter digests, the cache lifetime, usage facts, server-side fallback, the provider's own miss reason, failure records (with the owner tags' carrier block), and identity from headers and body as the proxy reads it (session, agent, task, Claude Code's session, an end-user id, owner labels, the credential's digest) |
| Streams | Anthropic's `message_start` / `message_delta` / `message_stop`, OpenAI chat's usage chunk (with `stream_options.include_usage`) and `[DONE]`, Responses' `response.completed`; an error event or a stream that ends before the model finished is a failure (`upstream_dropped`), as in the Python edge |
| Other calls | what one turn's record says about the edge's other calls (`fanout_age`, `shared_age` and `shared_write_pos`, `volatile_shared_*`), with the proxy's rules: requests in flight forgotten after 60 seconds, a failed call not counted as a write, 10,000 prefixes remembered per map, the least recently stored going first; per edge process, as each Python edge keeps its own |
| The sender | as `transport.Sender`: batches of 200 or 250 ms, six attempts with 0.5 to 8 s backoff on 408, 429, 5xx and transport errors, a refusal (other 4xx, a redirect) dropped at once, a full queue (10,000) dropped and counted, `X-Prefixwise-Token`; the gateway's own `reqwest` client, or one of its own (no redirects followed; TLS only with the `rustls-tls` feature) |
| **Not ported** | Gemini `generateContent`, Bedrock Converse and `invoke_model`, Azure's and Google Cloud's own paths (an Anthropic or OpenAI body sent there is read as its API), Anthropic message threads beyond one request (the Python edge keeps each thread's conversation; this crate keeps none, so a `continue` request is always recorded as one whose thread's start was not seen), the Redis record log (HTTP only), OpenTelemetry, the engine join (vLLM / SGLang KV events), the opt-in fixes (this crate never changes a request) |

Known limits, where this crate and the Python edge can differ:

- **JSON Python reads and this crate does not:** `NaN` or `Infinity`, a lone surrogate in a string, nesting deeper
  than 128 levels, bytes in UTF-16 or UTF-32. Such a body does not parse here (a stream event of the kind is
  recorded as `not_recorded`, as the Python edge records what it cannot read). A UTF-8 byte order mark is skipped,
  as `json.loads` skips it.
- **Numbers compared:** where the edge compares parsed values, an integer beyond 2^53 and a float are compared as
  floats (Python compares them exactly). No comparison the edge makes involves such a number.
- **Unicode versions:** NFC and the regexes' `\w` and `\d` follow the Unicode version of `unicode-normalization` and
  `regex` (16.0); Python 3.13 follows 15.1 (3.10 follows 14.0). They agree on every character assigned in 15.1; a
  character new in Unicode 16 can hash differently, as it already does between Python versions.
- **A stream event that only Python's JSON reader reads** (a lone surrogate, `NaN`, nesting past 128): the Python
  edge reads the event; this crate cannot, and records the turn as `not_recorded` rather than a success with part
  of its usage.
- **Identity headers longer than 256 characters** are ignored here; the proxy refuses such a request.
- **Numbers beyond 64 bits:** a token count over 2^63 is held at 2^63 - 1 (Python keeps every digit), and an
  `x-prefixwise-cache-ttl` of `nan` or `inf` is ignored (the Python edge writes `NaN` or `Infinity`, which is not
  JSON).
- **Shapes no API sends,** where Python raises and the Python edge records the request as unreadable: `messages` as
  an object, a message that is a bare string, `input` as a number. This crate fingerprints what it can of them.

## What it costs the gateway

One background thread builds every record; the request path only queues the turn as it was handed in (a body is
not even parsed there). Measured on the seven bodies Nasiko's router sent in the demo conversation (about 10 kB
each: a 9 kB system prompt, four tools, a growing history), handed in as the router's own `serde_json::Value`s, in
a release build on one core of a cloud container: **0.82 ms per turn** for `Recorder::build` (reading the body and
the answer, block hashes, request facts with their three masked prefix keys, usage facts); it was 19 ms before the
masks stopped running the backtracking engine across whole texts. What is left is mostly SHA-256 / HMAC over each
block four ways and writing canonical JSON. A debug build is about 15 times slower.

Text built to defeat the masks' candidate search costs more, bounded by the old full scan's cost: a 16 kB run of
hex digits or of digits about 4 ms a pattern, a 16 kB run of base64 characters about 6 ms.

So one gateway process records over 1,000 such turns a second. Turns beyond what the thread keeps up with wait in
its queue (1,024); past that they are dropped and counted (`SenderStats`), never waited for.

## Build and test

Stable Rust, 1.88 or later (`rust-version`; what the locked dependencies need: ICU, through reqwest's URL parsing), no `unsafe`. CI tests it on the latest stable and checks that it compiles on 1.88.

```bash
cd rust/prefixwise-edge
cargo test --all-features   # every conformance fixture, the sender, the layer
cargo clippy --all-targets --all-features -- -D warnings && cargo fmt --check
python e2e.py               # (from the repository root: python rust/prefixwise-edge/e2e.py) the end-to-end check
```

## Publishing

Not published: `publish = false` in `Cargo.toml`. To publish it to crates.io, a maintainer would need to:

1. Check that the name `prefixwise-edge` is free on crates.io, and own it (a crates.io account linked to GitHub).
2. Remove `publish = false`. Keep out of the package what only works inside the repository:
   `exclude = ["tests/fixtures.rs", "e2e.py"]` (the fixture tests read `tests/edge_fixtures/` at the repository's
   root; the end-to-end check needs the Python package). Advisable, not required (`license = "MIT"` is enough for
   crates.io): a copy of `LICENSE` beside `Cargo.toml`, since `cargo package` packs only the crate's directory.
   Links in this README to the repository's other files are absolute, so they work on crates.io.
3. Run `cargo package` and `cargo publish --dry-run` and look at the file list.
4. Pick a tag scheme apart from the Python package's (`prefixwise-edge-v0.1.0`), and a release job:
   crates.io's trusted publishing (GitHub OIDC, no stored token) or a `CARGO_REGISTRY_TOKEN` secret.
5. Decide the versioning promise: the crate follows `RECORD_VERSION` and the collector's wire form, so a
   collector upgrade that changes the record needs a crate release too.
