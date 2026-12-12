//! The request path only hands off: `Copies::hand_off` allocates nothing that grows with the bodies.
//! Its own test binary, with one test: the allocator counts every thread of the process.

use std::alloc::System;
use std::time::Duration;

use prefixwise_copy::{Bytes, Call, Config, Copies};
use stats_alloc::{Region, StatsAlloc, INSTRUMENTED_SYSTEM};

#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

fn per_call(copies: &Copies, n: usize, len: usize) -> f64 {
    let request = Bytes::from(vec![b'x'; len]);
    let response = Bytes::from(vec![b'y'; len]);
    let calls: Vec<Call> = (0..n)
        .map(|_| Call {
            provider: "anthropic",
            request: request.clone(),
            response: response.clone(),
            ..Call::default()
        })
        .collect();
    let region = Region::new(GLOBAL);
    for c in calls {
        assert!(copies.hand_off(c));
    }
    region.change().bytes_allocated as f64 / n as f64
}

#[test]
fn the_handoff_allocates_nothing_that_grows_with_the_bodies() {
    // A sender that cannot post (a listener that never accepts: the connect waits), so it does nothing meanwhile.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let mut cfg = Config::new(&format!("http://{}", listener.local_addr().unwrap()));
    cfg.batch = 1;
    cfg.timeout = Duration::from_secs(60);
    cfg.queue = 10_000;
    cfg.queue_bytes = 4 << 30; // (the batches share their bodies, but each copy counts them)
    let copies = Copies::spawn(cfg).unwrap();
    per_call(&copies, 10, 1_000); // (warm up)
    std::thread::sleep(Duration::from_millis(200));
    let least = |len| {
        (0..3)
            .map(|_| per_call(&copies, 100, len))
            .fold(f64::MAX, f64::min)
    };
    let (small, large) = (least(1_000), least(1_000_000));
    println!("bytes allocated per handoff: {small} (1 kB bodies), {large} (1 MB bodies)");
    assert!(
        (small - large).abs() <= 16.0,
        "the handoff's allocations do not depend on the bodies' size: {small} vs {large}"
    );
    assert!(large <= 256.0, "{large}");
}
