//! The request path only hands off: `Edge::record` allocates nothing that grows with the body. It does not parse
//! the body, copy it, or serialize anything; the turn is moved into the queue as it is (its bodies shared `Bytes`).
//!
//! Its own test binary, with one test: the allocator counts every thread of the process.

use std::alloc::System;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use prefixwise_edge::{Api, Edge, Options, Provider, Recorder, Response, SenderConfig, Turn};
use stats_alloc::{Region, StatsAlloc, INSTRUMENTED_SYSTEM};

#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

fn body(len: usize) -> Bytes {
    let filler = "x".repeat(len);
    Bytes::from(format!(
        "{{\"model\":\"claude-haiku-5-5\",\"max_tokens\":16,\"system\":\"{filler}\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]}}"
    ))
}

fn turns(n: usize, len: usize) -> Vec<Turn> {
    let request = body(len);
    let answer = Bytes::from_static(b"{\"id\":\"msg_1\",\"model\":\"claude-haiku-5-5\",\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}");
    (0..n)
        .map(|i| {
            let mut t = Turn::new(
                Provider::Anthropic,
                Api::Chat,
                request.clone(),
                Response::new(200, answer.clone()),
                1.0,
                2.0,
            )
            .header("x-prefixwise-session-id", "s");
            t.request_id = Some(format!("req-{i:06}"));
            t
        })
        .collect()
}

/// Bytes allocated by `record` for each of `n` turns of a `len`-byte body.
fn allocated_per_turn(edge: &Edge, n: usize, len: usize) -> f64 {
    let batch = turns(n, len);
    let region = Region::new(GLOBAL);
    let mut taken = 0;
    for t in batch {
        taken += edge.record(t) as usize;
    }
    let stats = region.change();
    assert_eq!(taken, n, "every turn was taken");
    stats.bytes_allocated as f64 / n as f64
}

#[test]
fn the_handoff_allocates_nothing_that_grows_with_the_body() {
    // The builders wait until the measurement is over, so the only work in the process is the handoff's.
    let (release, gate) = mpsc::channel::<()>();
    let gate = Arc::new(Mutex::new(gate));
    let options = Options {
        on_thread_start: Some(Arc::new(move |name: &str| {
            if name.starts_with("prefixwise-edge-build") {
                let _ = gate.lock().unwrap().recv();
            }
        })),
        shed_from: 1.0,
        // (the turns share one body per batch, but each counts its bytes against the queue's limit)
        limits: prefixwise_edge::Limits {
            queue_bytes: 1 << 30,
            ..prefixwise_edge::Limits::default()
        },
        ..Options::default()
    };
    let edge = Edge::spawn_with(
        Recorder::new(Some(b"k"), "test/1"),
        SenderConfig::new("http://127.0.0.1:9"),
        options,
    )
    .unwrap();
    // The least of three runs each: another thread of the process (the test harness, the sender's runtime) may
    // allocate a little during one. A copy or a parse of the body would be a megabyte a call.
    let least = |len| {
        (0..3)
            .map(|_| allocated_per_turn(&edge, 100, len))
            .fold(f64::MAX, f64::min)
    };
    let (small, large) = (least(1_000), least(1_000_000));
    println!("bytes allocated per handoff: {small} (1 kB body), {large} (1 MB body)");
    // (a few bytes either way are other threads': a copy or parse of the body would be a megabyte a call)
    assert!(
        (small - large).abs() <= 16.0,
        "the handoff's allocations do not depend on the body's size: {small} vs {large}"
    );
    assert!(
        large <= 512.0,
        "a handoff allocates its box and nothing else: {large} bytes"
    );
    drop(release);
}
