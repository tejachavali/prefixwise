# prefixwise-edge

The Prefixwise **edge** for gateways written in Rust: in the gateway's own process, it fingerprints the request the
gateway sent to an LLM provider (hashes of its blocks, never the text), exactly as the Python edge does.

It builds the **turn record** the Python edge builds for the same request, response and clock, byte for byte, and
sends it to a `prefixwise collect` server in the background. Prompt text never leaves the gateway's process. Status:
the record and the sender; a tower layer and a stream reader follow in the next change of this stack. Not published
to crates.io.

```rust
use prefixwise_edge::{unix_seconds, Api, Provider, Recorder, Response, Sender, SenderConfig, Turn};

// Once per process, inside the tokio runtime:
let recorder = Recorder::new(Some(b"per-install key"), "my-router/1.4.0");
let sender = Sender::spawn(SenderConfig::new("http://collector:8081"))?; // Err outside a runtime

// Per provider call, after the response is in hand:
let turn = Turn::new(Provider::Anthropic, Api::Chat, sent_body, Response::new(200, payload), sent_at, done_at)
    .header("x-api-key", &provider_key)               // only a 12-hex digest of it is kept
    .header("x-prefixwise-session-id", &conversation); // and the agent, task, team, org, project
sender.send(&recorder.build(&turn));                   // never blocks; dropped and counted when the queue is full
```

`build` is CPU work (hashing and masking the whole prompt); run it off the request path (`spawn_blocking`, or the
`Edge` that comes with the next change, which keeps one thread for it).

## Byte for byte with the Python edge

The Python edge is the reference. `tools/edge_fixtures.py` (repository root) runs request shapes through it with a
fixed key, salt and clock and saves what it built, byte for byte, as
[conformance fixtures](../../tests/edge_fixtures/README.md). `cargo test` replays every fixture through this crate
and compares: the blocks extracted from each request, each block's four hashes (`raw`, `canonical`, `masked`,
`unspaced`), its size, its volatile kinds and its segment digests, and the record's wire bytes as the Python edge
sends them (`json.dumps(record.to_dict())`).

```rust
use prefixwise_edge::{fingerprint_request, Fingerprinter, Provider, SegmentSalt};

let fp = Fingerprinter::new(Some(b"per-install key"), SegmentSalt::random());
let body: serde_json::Value = serde_json::from_slice(&sent_body)?;
for block in fingerprint_request(&fp, Provider::Anthropic, &body) {
    println!("{} {} {}", block.role, block.canonical, block.byte_length); // hashes and sizes only
}
```

What makes that hold:

- **JSON as Python writes it** (`pyjson.rs`): key order (as sent, or sorted by code point), Python's separators,
  `ensure_ascii`, and numbers as Python reads and writes them (an integer keeps every digit; a float is written as
  `repr` writes it: `1e+16`, `1e-05`, `100.0`). Bodies are parsed with `serde_json`'s `preserve_order` and
  `arbitrary_precision`, so a number keeps the literal it was sent with.
- **The volatile masks** (`masks.rs`): each of Python's patterns ported one by one, with Python's word characters
  (`\w` is a letter, a number or `_`; the regex crate's also takes combining marks) and Python's word boundaries.
  `fancy-regex` rather than the `regex` crate: the patterns use lookbehind and lookahead (`(?<!\d)`, a word
  boundary on Python's `\w`), which `regex` does not have, and rewriting each pattern without them would be a second
  design to keep equal to the first. `fancy-regex` backtracks as Python's `re` does; its backtrack limit is turned
  off, because the default limit, counted over a whole search, made the date pattern stop matching about 85 kB into
  a block with no error (a conformance fixture holds that case).
- **NFC** for canonical hashes (`unicode-normalization`), HMAC-SHA256 with the per-install key (`hmac`, `sha2`).

## What is ported, and what is not

| | |
|---|---|
| Anthropic Messages | blocks in prefix order (tools, system, messages), cache markers removed (a `cache_control` inside a schema or a tool call's input is content and stays), a string and a block of only `type` and `text` as one form, thinking dropped on the models that drop it |
| OpenAI Chat Completions, Responses | tools, the leading system and developer messages (or `instructions`), the conversation; a function call's output as a tool result |
| Hashes | all four, keyed with the per-install key when set; volatile kinds; segment digests of large system and tool blocks (keyed with a random per-process salt, never sent) |
| The record | a response Python cannot read (a usage value its `int()` refuses, a usage or payload that is not an object) recorded as `not_recorded`, as the Python edge records it; the request facts (prefix keys, positions and breakpoints, per-message digests, cache key, wait tool, what the turn waited on), parameter digests, the cache lifetime, usage facts, server-side fallback, the provider's own miss reason, failure records (with the owner tags' carrier block), and identity from headers and body as the proxy reads it (session, agent, task, Claude Code's session, an end-user id, owner labels, the credential's digest) |
| The sender | as `transport.Sender`: batches of 200 or 250 ms, six attempts with 0.5 to 8 s backoff on 408, 429, 5xx and transport errors, a refusal (other 4xx, a redirect) dropped at once, a full queue (10,000) dropped and counted, `X-Prefixwise-Token`; rustls, no redirects followed |
| **Not ported** | Gemini `generateContent`, Bedrock Converse and `invoke_model`, Azure's and Google Cloud's own paths (an Anthropic or OpenAI body sent there is read as its API), Anthropic message threads beyond one request (the Python edge keeps each thread's conversation; this crate keeps none, so a `continue` request is always recorded as one whose thread's start was not seen), the facts that need the edge's other requests (`fanout_age`, `shared_*`, `volatile_shared_*`: always empty, so `sent_before_cache_written`, `shared_prefix_not_reused` and `volatile_prefix_at_start` are never named for this edge's turns), the Redis record log (HTTP only), OpenTelemetry, the engine join (vLLM / SGLang KV events), the opt-in fixes (this crate never changes a request) |

Known limits, where this crate and the Python edge can differ:

- **JSON Python reads and `serde_json` does not:** `NaN` or `Infinity`, a lone surrogate in a string, nesting deeper
  than 128 levels. Such a body does not parse here.
- **`serde_json`'s private number key:** with `arbitrary_precision`, an object that is exactly
  `{"$serde_json::private::Number": "1"}` is read as the number 1. No API defines such a field.
- **Unicode versions:** NFC and the regexes' `\w` and `\d` follow the Unicode version of `unicode-normalization` and
  `regex` (16.0); Python 3.13 follows 15.1 (3.10 follows 14.0). They agree on every character assigned in 15.1; a
  character new in Unicode 16 can hash differently, as it already does between Python versions.
- **Identity headers longer than 256 characters** are ignored here; the proxy refuses such a request.
- **Numbers beyond 64 bits:** a token count over 2^63 is held at 2^63 - 1 (Python keeps every digit), and an
  `x-prefixwise-cache-ttl` of `nan` or `inf` is ignored (the Python edge writes `NaN` or `Infinity`, which is not
  JSON).
- **Shapes no API sends,** where Python raises and the Python edge records the request as unreadable: `messages` as
  an object, a message that is a bare string, `input` as a number. This crate fingerprints what it can of them.

## Build and test

Stable Rust (1.82 or later), no `unsafe`.

```bash
cd rust/prefixwise-edge
cargo test                  # every conformance fixture
cargo clippy --all-targets -- -D warnings && cargo fmt --check
```
