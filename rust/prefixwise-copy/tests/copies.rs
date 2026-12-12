//! Copies go on the side: handed off, sent in the background, counted when lost; the request never waits.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use prefixwise_copy::{Bytes, Call, Config, Copies};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// A stand-in intake: keeps each post's body; `answer` false: takes the post and never answers.
async fn intake(answer: bool) -> (String, Arc<Mutex<Vec<Vec<u8>>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let got = Arc::new(Mutex::new(Vec::new()));
    let kept = got.clone();
    tokio::spawn(async move {
        loop {
            let (mut sock, _) = listener.accept().await.unwrap();
            let kept = kept.clone();
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 65536];
                loop {
                    let n = sock.read(&mut chunk).await.unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
                        continue;
                    };
                    let head = String::from_utf8_lossy(&buf[..i]).to_lowercase();
                    let len: usize = head
                        .lines()
                        .find_map(|l| {
                            l.strip_prefix("content-length:")
                                .map(|v| v.trim().parse().unwrap())
                        })
                        .unwrap_or(0);
                    if buf.len() < i + 4 + len {
                        continue;
                    }
                    kept.lock().unwrap().push(buf[i + 4..i + 4 + len].to_vec());
                    if !answer {
                        tokio::time::sleep(Duration::from_secs(3600)).await;
                    }
                    let reply = "{\"queued\": 1, \"dropped\": 0, \"rejected\": 0}";
                    let resp = format!(
                        "HTTP/1.1 202 Accepted\r\ncontent-length: {}\r\n\r\n{reply}",
                        reply.len()
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    buf.drain(..i + 4 + len);
                }
            });
        }
    });
    (url, got)
}

fn call(i: usize) -> Call {
    Call {
        provider: "anthropic",
        start_time: 100.0 + i as f64,
        end_time: 101.0 + i as f64,
        status: 200,
        request: Bytes::from(format!(
            "{{\"model\":\"m\",\"messages\":[{{\"role\":\"user\",\"content\":\"q{i}\"}}]}}"
        )),
        response: Bytes::from_static(
            b"{\"id\":\"msg\",\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}",
        ),
        labels: vec![],
    }
    .label("x-prefixwise-session-id", "conv-1")
}

fn wait(copies: &Copies, done: impl Fn(&prefixwise_copy::Stats) -> bool) {
    for _ in 0..500 {
        if done(&copies.stats()) {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("not reached: {:?}", copies.stats());
}

#[tokio::test(flavor = "multi_thread")]
async fn copies_reach_the_intake_with_their_bodies_as_they_were() {
    let (url, got) = intake(true).await;
    let mut cfg = Config::new(&url);
    cfg.edge = Some("test-router/1.0".into());
    let copies = Copies::spawn(cfg).unwrap();
    for i in 0..3 {
        assert!(copies.hand_off(call(i)));
    }
    let c = copies.clone();
    tokio::task::spawn_blocking(move || wait(&c, |s| s.sent == 3))
        .await
        .unwrap();
    let posted: Vec<u8> = got.lock().unwrap().concat();
    let text = String::from_utf8(posted).unwrap();
    for i in 0..3 {
        assert!(text.contains(&format!("\"request\":{{\"model\":\"m\",\"messages\":[{{\"role\":\"user\",\"content\":\"q{i}\"}}]}}")));
    }
    assert!(text.contains("\"edge\":\"test-router/1.0\""));
    assert_eq!(copies.stats().pending, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_full_queue_drops_and_counts_and_never_waits() {
    let (url, _got) = intake(false).await; // the sender's first post never ends
    let mut cfg = Config::new(&url);
    cfg.queue = 2;
    cfg.batch = 1;
    cfg.timeout = Duration::from_secs(60);
    let copies = Copies::spawn(cfg).unwrap();
    assert!(copies.hand_off(call(0)));
    let c = copies.clone();
    tokio::task::spawn_blocking(move || wait(&c, |_| true))
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await; // (the first is in its post)
    let start = std::time::Instant::now();
    let taken = (1..11).filter(|i| copies.hand_off(call(*i))).count();
    assert!(
        start.elapsed() < Duration::from_millis(50),
        "handing off never waits"
    );
    assert_eq!(taken, 2);
    let s = copies.stats();
    assert_eq!((s.handed_off, s.dropped), (11, 8));
}

#[test]
fn a_post_that_fails_is_counted_and_not_retried() {
    let copies = Copies::spawn(Config::new("http://127.0.0.1:9")).unwrap(); // nothing listens there
    for i in 0..3 {
        copies.hand_off(call(i));
    }
    wait(&copies, |s| s.failed == 3);
    let s = copies.stats();
    assert_eq!((s.sent, s.dropped, s.failed, s.pending), (0, 0, 3, 0));
}

#[tokio::test(flavor = "multi_thread")]
async fn after_response_hands_off_when_the_body_is_dropped() {
    let (url, got) = intake(true).await;
    let copies = Copies::spawn(Config::new(&url)).unwrap();
    let mut c = call(0);
    c.end_time = 0.0;
    let guard = copies.after_response(c);
    assert_eq!(copies.stats().handed_off, 0);
    drop(guard); // (the response body that held it was written and dropped)
    let cc = copies.clone();
    tokio::task::spawn_blocking(move || wait(&cc, |s| s.sent == 1))
        .await
        .unwrap();
    let text = String::from_utf8(got.lock().unwrap().concat()).unwrap();
    assert!(
        !text.contains("\"end_time\":0,"),
        "the end time is set when the guard goes: {text}"
    );
}

#[test]
fn close_sends_what_is_queued() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let (url, got) = rt.block_on(intake(true));
    let copies = Copies::spawn(Config::new(&url)).unwrap();
    for i in 0..5 {
        copies.hand_off(call(i));
    }
    copies.close(Duration::from_secs(5));
    assert_eq!(copies.stats().sent, 5);
    assert!(!got.lock().unwrap().is_empty());
    assert!(!copies.hand_off(call(9)), "closed: dropped and counted");
}
