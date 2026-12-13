//! How long the request path's handoff takes: `Edge::record` for 10 kB and 185 kB bodies, one call every 500 µs
//! (2,000 turns a second) while the builder works through them on its own thread.
//!
//! `cargo run --release --example handoff`

use std::time::{Duration, Instant};

use bytes::Bytes;
use prefixwise_edge::{Api, Edge, Provider, Recorder, Response, SenderConfig, Turn};

fn body(len: usize) -> Bytes {
    let filler = "lorem ipsum ".repeat(len / 12);
    Bytes::from(format!(
        "{{\"model\":\"claude-haiku-5-5\",\"max_tokens\":16,\"system\":\"{filler}\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]}}"
    ))
}

fn main() {
    let answer = Bytes::from_static(
        b"{\"id\":\"msg_1\",\"model\":\"claude-haiku-5-5\",\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}",
    );
    for len in [10_000, 185_000] {
        let edge = Edge::spawn(
            Recorder::new(Some(b"k"), "handoff/1"),
            SenderConfig::new("http://127.0.0.1:9"),
        )
        .unwrap();
        let request = body(len);
        let n = 10_000;
        let mut took = Vec::with_capacity(n);
        let mut next = Instant::now();
        for i in 0..n {
            while Instant::now() < next {
                std::hint::spin_loop();
            }
            next += Duration::from_micros(500);
            let mut t = Turn::new(
                Provider::Anthropic,
                Api::Chat,
                request.clone(),
                Response::new(200, answer.clone()),
                1.0,
                2.0,
            )
            .header("x-prefixwise-session-id", "s");
            t.request_id = Some(format!("r{i}"));
            let start = Instant::now();
            edge.record(t);
            took.push(start.elapsed());
        }
        took.sort();
        let q = |p: f64| took[((n as f64 * p) as usize).min(n - 1)].as_nanos();
        let w = edge.work();
        println!(
            "{} kB body: handoff p50 {} ns, p99 {} ns, p99.9 {} ns, max {} ns; built {}, shed {}, dropped {}",
            len / 1000,
            q(0.5),
            q(0.99),
            q(0.999),
            took[n - 1].as_nanos(),
            w.built,
            w.shed,
            w.dropped
        );
    }
}
