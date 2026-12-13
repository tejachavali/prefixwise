# prefixwise-copy

Send Prefixwise a copy of each finished LLM call, **on the side**. The gateway calls its provider directly, exactly
as it does without Prefixwise; after the answer has been written to the client, it hands the call (the bytes it
already holds) to a bounded queue, and a background thread posts copies to `prefixwise collect` running beside it
(its own container or cores). All parsing, fingerprinting and judging happen in that process, never in the gateway.

- **The request path only hands off.** `Copies::hand_off` moves the call into a queue with `try_send`: no lock, no
  parsing, no copy of a body (the bodies are shared `Bytes`). A test counts its allocations: the same for 1 kB and
  1 MB bodies (`tests/handoff_alloc.rs`).
- **No parser, and a body is never trusted.** This crate has no JSON library, so it cannot read a prompt. Each body
  travels as a JSON string, escaped on the sender's thread: a client can send anything as a request body (the
  gateway copies what it sent, even one the provider refused), and whatever it holds stays inside its own copy. The
  intake parses it there and refuses that copy alone if it is not JSON. Labels, times and status come only from the
  `Call`'s own fields.
- **Bounded in bytes.** A copy over 16 MiB is not taken (`too_large`); the queue holds at most 1,000 copies and
  256 MiB of the gateway's bodies (what a hung intake can keep of its memory; `dropped` past either); copies are
  posted 8 MiB at a time, and one too large to post at all (over 30 MiB written; the intake takes 32 MiB a post) is
  counted `too_large`. `Config` sets each.
- **Lost copies are counted, never waited for.** A full queue drops the copy (`dropped`); a post the intake does not
  accept is counted (`failed`) and never retried (the intake would judge a retried copy twice). `Copies::stats`.
  CI runs a body built to forge a second copy, an HTML 502 answer and 100 copies of 500 kB against a real
  `prefixwise collect`: no forged row, one failed request's row, every large copy judged.
- **Its own thread.** The sender runs on a thread (`prefixwise-copy`) with a one-thread tokio runtime of its own:
  no task on the gateway's runtime, and no runtime needed to start it.

```toml
# not on crates.io yet: from this repository
prefixwise-copy = { git = "https://github.com/tejachavali/prefixwise" }
```

```rust
use prefixwise_copy::{now, Bytes, Call, Config, Copies};

// Once per process: the intake beside the gateway.
let copies = Copies::spawn(Config::new("http://127.0.0.1:8081"))?;

// Per call: the body sent upstream is the `Bytes` given to reqwest (`.body(sent.clone())`), the answer the
// `Bytes` read back (`resp.bytes().await?`, parsed by the gateway as before). Clones are reference counts.
let call = Call {
    provider: "anthropic",
    start_time,                     // unix seconds, before the upstream call (prefixwise_copy::now())
    end_time: 0.0,                  // set when the guard below goes
    status: status.as_u16(),
    request: sent.clone(),
    response: answer.clone(),
    labels: vec![],
}
.label("x-prefixwise-session-id", conversation_id)
.label("x-prefixwise-team", team);

// After the answer is written: move the guard into the client's response body; it hands off when the body is
// dropped (written, or the client left). With axum:
let guard = copies.after_response(call);
let body = axum::body::Body::from_stream(futures_util::StreamExt::map(
    futures_util::stream::once(async move { Ok::<_, std::convert::Infallible>(answer) }),
    move |chunk| { let _ = &guard; chunk },
));
// (or, where the gateway has its own after-response hook: copies.hand_off(call))

// At shutdown (blocks: not on a runtime worker that must keep serving):
copies.close(std::time::Duration::from_secs(2));
```

A streamed answer: hand off the message the stream added up to (its id and usage) as `response`, or keep the
stream's bytes and let the gateway's own stream reader give it. `Call::labels` never carries a provider credential;
the intake does not need one.

Run the intake beside the gateway: `prefixwise collect --port 8081` (Python, this repository), in the same pod
with CPU and memory limits of its own, or pinned to other cores (`taskset`). Copies then go no further than the
pod; the ledger's rows (hashes, counts, causes, costs) leave it, for example through `--sink`. See the GUIDE,
"Gateways in other languages: send a copy of each call".

Compared with the edge crate (`rust/prefixwise-edge`): that one fingerprints in the gateway's process (on its own
threads), so prompts never leave the process; it costs the gateway CPU. This one costs the gateway a handoff and a
background post per batch, and the judging happens elsewhere.
