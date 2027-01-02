//! Under load the request path drops turns: a drop takes no lock and allocates nothing of its own (the turn's box,
//! made by the handoff, is all). Its own test binary, with one test: the allocator counts every thread.

use std::alloc::System;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use prefixwise_edge::{Api, Edge, Options, Provider, Recorder, Response, SenderConfig, Turn};
use stats_alloc::{Region, StatsAlloc, INSTRUMENTED_SYSTEM};

#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

fn turn() -> Turn {
    let mut t = Turn::new(
        Provider::Anthropic,
        Api::Chat,
        Bytes::from_static(b"{\"model\":\"m\",\"messages\":[]}"),
        Response::new(200, Bytes::from_static(b"{}")),
        1.0,
        2.0,
    );
    t.request_id = Some("req-1".into()); // (moved to the builder, which lets go of the request)
    t
}

#[test]
fn a_dropped_turn_allocates_only_its_own_box() {
    let (release, gate) = mpsc::channel::<()>();
    let gate = Arc::new(Mutex::new(gate));
    let options = Options {
        queue: 1,
        shed_from: 1.0,
        on_thread_start: Some(Arc::new(move |name: &str| {
            if name.starts_with("prefixwise-edge-build") {
                let _ = gate.lock().unwrap().recv();
            }
        })),
        ..Options::default()
    };
    let edge = Edge::spawn_with(
        Recorder::new(None, "t/1"),
        SenderConfig::new("http://127.0.0.1:9"),
        options,
    )
    .unwrap();
    assert!(edge.record(turn())); // the queue's one place
    assert!(!edge.record(turn())); // (the first drop of its kind warns, once)
                                   // The least of three samples: another thread of the process may allocate a little during one (seen on CI).
    let per = (0..3)
        .map(|_| {
            let turns: Vec<Turn> = (0..100).map(|_| turn()).collect();
            let region = Region::new(GLOBAL);
            for t in turns {
                assert!(!edge.record(t));
            }
            region.change().bytes_allocated as f64 / 100.0
        })
        .fold(f64::MAX, f64::min);
    println!("bytes allocated per dropped turn: {per}");
    assert!(
        per <= 256.0,
        "a drop allocates its box and nothing else: {per}"
    );
    assert_eq!(edge.work().dropped, 301);
    drop(release);
}
