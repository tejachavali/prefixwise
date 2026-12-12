# prefixwise-edge

The Prefixwise **edge** for gateways written in Rust: in the gateway's own process, it fingerprints the request the
gateway sent to an LLM provider (hashes of its blocks, never the text), exactly as the Python edge does.

Status: **fingerprinting only.** The turn record, the sender to a collector and the tower layer follow in the next
changes of this stack. Not published to crates.io.

## Byte for byte with the Python edge

The Python edge is the reference. `tools/edge_fixtures.py` (repository root) runs request shapes through it with a
fixed key, salt and clock and saves what it built, byte for byte, as
[conformance fixtures](../../tests/edge_fixtures/README.md). `cargo test` replays every fixture through this crate
and compares: the blocks extracted from each request, and each block's four hashes (`raw`, `canonical`, `masked`,
`unspaced`), its size, its volatile kinds and its segment digests.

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
| **Not ported** | Gemini `generateContent`, Bedrock Converse and `invoke_model`, Azure's and Google Cloud's own paths (an Anthropic or OpenAI body sent there is read as its API), Anthropic message threads beyond one request (the Python edge keeps each thread's conversation; this crate keeps none, so no rendered hashes and no rebuilt replies), the engine join (vLLM / SGLang KV events), the opt-in fixes (this crate never changes a request) |

Known limits, where this crate and the Python edge can differ:

- **JSON Python reads and `serde_json` does not:** `NaN` or `Infinity`, a lone surrogate in a string, nesting deeper
  than 128 levels. Such a body does not parse here.
- **`serde_json`'s private number key:** with `arbitrary_precision`, an object that is exactly
  `{"$serde_json::private::Number": "1"}` is read as the number 1. No API defines such a field.
- **Unicode versions:** NFC and the regexes' `\w` and `\d` follow the Unicode version of `unicode-normalization` and
  `regex` (16.0); Python 3.13 follows 15.1 (3.10 follows 14.0). They agree on every character assigned in 15.1; a
  character new in Unicode 16 can hash differently, as it already does between Python versions.
- **Shapes no API sends,** where Python raises and the Python edge records the request as unreadable: `messages` as
  an object, a message that is a bare string, `input` as a number. This crate fingerprints what it can of them.

## Build and test

Stable Rust (1.82 or later), no `unsafe`.

```bash
cd rust/prefixwise-edge
cargo test                  # every conformance fixture
cargo clippy --all-targets -- -D warnings && cargo fmt --check
```
