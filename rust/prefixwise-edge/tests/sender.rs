//! The sender against a collector on a local port: what reaches `POST /api/v1/ingest`, and what is counted when
//! the collector is slow, down, or refuses.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use prefixwise_edge::{Sender, SenderConfig};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// A collector that answers each request with the next scripted status (the last one repeats) and keeps the
/// bodies it was sent.
struct Collector {
    url: String,
    bodies: Arc<Mutex<Vec<(String, Value)>>>,
}

async fn collector(script: Vec<u16>) -> Collector {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let bodies = Arc::new(Mutex::new(Vec::new()));
    let kept = bodies.clone();
    tokio::spawn(async move {
        let mut n = 0usize;
        loop {
            let (mut sock, _) = listener.accept().await.unwrap();
            let status = script[n.min(script.len() - 1)];
            n += 1;
            let kept = kept.clone();
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 65536];
                let (head_end, length) = loop {
                    let got = sock.read(&mut chunk).await.unwrap();
                    if got == 0 {
                        return;
                    }
                    buf.extend_from_slice(&chunk[..got]);
                    if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&buf[..i]).to_lowercase();
                        let len = head
                            .lines()
                            .find_map(|l| {
                                l.strip_prefix("content-length:")
                                    .map(|v| v.trim().parse::<usize>().unwrap())
                            })
                            .unwrap_or(0);
                        break (i + 4, len);
                    }
                };
                while buf.len() < head_end + length {
                    let got = sock.read(&mut chunk).await.unwrap();
                    buf.extend_from_slice(&chunk[..got]);
                }
                let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
                let body: Value =
                    serde_json::from_slice(&buf[head_end..head_end + length]).unwrap();
                let records = body["records"].as_array().map_or(0, |r| r.len());
                kept.lock().unwrap().push((head, body));
                let reply = if status == 200 {
                    format!("{{\"accepted\": {records}, \"duplicates\": 0, \"rejected\": []}}")
                } else {
                    "{}".into()
                };
                let resp = format!(
                    "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{reply}",
                    reply.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            });
        }
    });
    Collector { url, bodies }
}

fn config(url: &str) -> SenderConfig {
    let mut c = SenderConfig::new(url);
    c.flush = Duration::from_millis(20);
    c.backoff = Duration::from_millis(10);
    c
}

fn record(i: usize) -> String {
    format!("{{\"request_id\": \"r{i}\", \"version\": 1}}")
}

#[tokio::test]
async fn records_arrive_in_order_in_one_batch_with_the_token() {
    let c = collector(vec![200]).await;
    let mut cfg = config(&c.url);
    cfg.token = Some("secret-token".into());
    let sender = Sender::spawn(cfg).unwrap();
    for i in 0..5 {
        assert!(sender.send_wire(record(i)));
    }
    sender.close(Duration::from_secs(5)).await;
    let bodies = c.bodies.lock().unwrap();
    assert_eq!(bodies.len(), 1);
    let (head, body) = &bodies[0];
    assert!(head.starts_with("POST /api/v1/ingest "), "{head}");
    assert!(head
        .to_lowercase()
        .contains("x-prefixwise-token: secret-token"));
    let ids: Vec<&str> = body["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["request_id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["r0", "r1", "r2", "r3", "r4"]);
    let stats = sender.stats();
    assert_eq!((stats.queued, stats.sent, stats.dropped), (5, 5, 0));
}

#[tokio::test]
async fn a_full_batch_is_sent_without_waiting_and_the_rest_follows() {
    let c = collector(vec![200]).await;
    let mut cfg = config(&c.url);
    cfg.batch_size = 3;
    let sender = Sender::spawn(cfg).unwrap();
    for i in 0..7 {
        sender.send_wire(record(i));
    }
    sender.close(Duration::from_secs(5)).await;
    let sizes: Vec<usize> = c
        .bodies
        .lock()
        .unwrap()
        .iter()
        .map(|(_, b)| b["records"].as_array().unwrap().len())
        .collect();
    assert_eq!(sizes, [3, 3, 1]);
    assert_eq!(sender.stats().sent, 7);
}

#[tokio::test]
async fn a_collector_that_is_down_is_retried_with_backoff_until_it_answers() {
    let c = collector(vec![503, 502, 200]).await;
    let sender = Sender::spawn(config(&c.url)).unwrap();
    sender.send_wire(record(1));
    tokio::time::sleep(Duration::from_millis(400)).await;
    let stats = sender.stats();
    assert_eq!((stats.sent, stats.retries, stats.dropped), (1, 2, 0));
    assert_eq!(c.bodies.lock().unwrap().len(), 3);
    sender.close(Duration::from_secs(1)).await;
}

#[tokio::test]
async fn a_refused_batch_is_dropped_at_once_and_counted() {
    let c = collector(vec![401]).await;
    let sender = Sender::spawn(config(&c.url)).unwrap();
    sender.send_wire(record(1));
    sender.send_wire(record(2));
    tokio::time::sleep(Duration::from_millis(300)).await;
    let stats = sender.stats();
    assert_eq!(
        (
            stats.sent,
            stats.dropped,
            stats.retries,
            stats.failed_batches
        ),
        (0, 2, 0, 0)
    );
    assert!(stats.last_error.unwrap().contains("401"));
    assert_eq!(c.bodies.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn a_batch_that_never_gets_through_is_dropped_after_its_last_attempt() {
    let c = collector(vec![500]).await;
    let mut cfg = config(&c.url);
    cfg.max_attempts = 3;
    let sender = Sender::spawn(cfg).unwrap();
    sender.send_wire(record(1));
    tokio::time::sleep(Duration::from_millis(400)).await;
    let stats = sender.stats();
    assert_eq!(
        (stats.dropped, stats.retries, stats.failed_batches),
        (1, 3, 1)
    );
}

#[tokio::test]
async fn a_full_queue_drops_and_counts_and_never_blocks() {
    // Nothing listens on this port's collector until long after: every send must return at once.
    let mut cfg = config("http://127.0.0.1:9");
    cfg.queue_size = 4;
    cfg.max_attempts = 1;
    let sender = Sender::spawn(cfg).unwrap();
    let start = std::time::Instant::now();
    let accepted = (0..1000).filter(|i| sender.send_wire(record(*i))).count();
    assert!(
        start.elapsed() < Duration::from_millis(200),
        "send blocked: {:?}",
        start.elapsed()
    );
    assert!(accepted <= 5, "accepted {accepted}");
    assert!(sender.stats().dropped >= 995);
}

#[tokio::test]
async fn a_closed_sender_refuses_and_counts() {
    let c = collector(vec![200]).await;
    let sender = Sender::spawn(config(&c.url)).unwrap();
    sender.close(Duration::from_secs(1)).await;
    assert!(!sender.send_wire(record(1)));
    assert_eq!(sender.stats().dropped, 1);
    sender.close(Duration::from_secs(1)).await; // a second close does nothing
}

#[test]
fn outside_a_tokio_runtime_the_sender_says_so_rather_than_panicking() {
    assert!(Sender::spawn(SenderConfig::new("http://127.0.0.1:9")).is_err());
}

#[tokio::test]
async fn a_close_that_runs_out_of_time_counts_every_record_once() {
    // A collector that never answers: the drain cannot finish within the close's time.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let mut held = Vec::new();
        loop {
            let (sock, _) = listener.accept().await.unwrap();
            held.push(sock); // read nothing, answer nothing
        }
    });
    let mut cfg = config(&url);
    cfg.batch_size = 2;
    let sender = Sender::spawn(cfg).unwrap();
    for i in 0..5 {
        sender.send_wire(record(i));
    }
    sender.close(Duration::from_millis(300)).await;
    let s = sender.stats();
    assert_eq!(s.queued, 5);
    assert_eq!(s.sent + s.rejected + s.dropped, 5, "{s:?}");
    tokio::time::sleep(Duration::from_millis(200)).await; // the aborted task counts nothing more
    let after = sender.stats();
    assert_eq!(after.sent + after.rejected + after.dropped, 5, "{after:?}");
}

#[tokio::test]
async fn closing_while_a_collector_is_down_does_not_wait_out_the_backoff() {
    // As the Python edge's sender: once closing, a failing batch gets no more waits; the rest get one attempt.
    let c = collector(vec![503]).await;
    let sender = Sender::spawn(config_with_backoff(&c.url, Duration::from_secs(2))).unwrap();
    sender.send_wire(record(1));
    tokio::time::sleep(Duration::from_millis(200)).await; // the first attempt failed: now in its backoff
    sender.send_wire(record(2));
    let start = std::time::Instant::now();
    sender.close(Duration::from_secs(5)).await;
    assert!(
        start.elapsed() < Duration::from_millis(1500),
        "close took {:?}",
        start.elapsed()
    );
    let s = sender.stats();
    assert_eq!((s.dropped, s.pending), (2, 0), "{s:?}");
}

fn config_with_backoff(url: &str, backoff: Duration) -> SenderConfig {
    let mut c = config(url);
    c.backoff = backoff;
    c
}

#[tokio::test]
async fn the_gateways_own_client_is_used_when_given() {
    // A gateway's client carries its TLS roots (a private CA, pinned roots) and proxies: the edge uses it as it is.
    let c = collector(vec![200]).await;
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert("x-from-the-gateway", "yes".parse().unwrap());
    let client = reqwest::Client::builder()
        .default_headers(headers)
        .build()
        .unwrap();
    let sender = Sender::spawn(config(&c.url).client(client)).unwrap();
    assert!(sender.send_wire(record(0)));
    sender.close(Duration::from_secs(5)).await;
    let bodies = c.bodies.lock().unwrap();
    assert_eq!(bodies.len(), 1);
    assert!(
        bodies[0]
            .0
            .to_lowercase()
            .contains("x-from-the-gateway: yes"),
        "{}",
        bodies[0].0
    );
}
