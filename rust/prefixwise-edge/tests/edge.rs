//! The edge beside a gateway: the request path hands off and returns; the edge's own threads do the work, and under
//! pressure the edge sheds its own work (honestly marked), never the gateway's.

use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use prefixwise_edge::{
    Api, Edge, Options, Provider, Recorder, Request, Response, SegmentSalt, SenderConfig, Turn,
};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

async fn collector() -> (String, Arc<Mutex<Vec<Value>>>) {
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
                    let n = sock.read(&mut chunk).await.unwrap();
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
                        .unwrap();
                    while buf.len() < i + 4 + len {
                        let n = sock.read(&mut chunk).await.unwrap();
                        buf.extend_from_slice(&chunk[..n]);
                    }
                    let body: Value = serde_json::from_slice(&buf[i + 4..i + 4 + len]).unwrap();
                    let n = body["records"].as_array().unwrap().len();
                    kept.lock()
                        .unwrap()
                        .extend(body["records"].as_array().unwrap().iter().cloned());
                    let reply =
                        format!("{{\"accepted\": {n}, \"duplicates\": 0, \"rejected\": []}}");
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\n\r\n{reply}",
                        reply.len()
                    );
                    sock.write_all(resp.as_bytes()).await.unwrap();
                    buf.drain(..i + 4 + len);
                }
            });
        }
    });
    (url, got)
}

const ANSWER: &[u8] = b"{\"id\":\"msg_1\",\"model\":\"claude-haiku-5-5-20261001\",\"usage\":{\"input_tokens\":12,\"cache_read_input_tokens\":900,\"cache_creation_input_tokens\":0,\"output_tokens\":3}}";

fn request_body(i: usize) -> Bytes {
    Bytes::from(format!(
        "{{\"model\":\"claude-haiku-5-5\",\"max_tokens\":16,\"system\":\"be brief\",\"messages\":[{{\"role\":\"user\",\"content\":\"question {i}\"}}]}}"
    ))
}

fn turn(i: usize) -> Turn {
    let mut t = Turn::new(
        Provider::Anthropic,
        Api::Chat,
        request_body(i),
        Response::new(200, Bytes::from_static(ANSWER)),
        100.0 + i as f64,
        101.0 + i as f64,
    )
    .header("x-prefixwise-session-id", "conv-1")
    .header("x-prefixwise-team", "search");
    t.request_id = Some(format!("req-{i}"));
    t
}

/// An edge whose builders wait for `release` before they take any work.
fn paused(url: &str, queue: usize, shed_from: f64) -> (Edge, mpsc::Sender<()>) {
    let (release, gate) = mpsc::channel::<()>();
    let gate = Arc::new(Mutex::new(gate));
    let options = Options {
        queue,
        shed_from,
        on_thread_start: Some(Arc::new(move |name: &str| {
            if name.starts_with("prefixwise-edge-build") {
                let _ = gate.lock().unwrap().recv();
            }
        })),
        ..Options::default()
    };
    let mut cfg = SenderConfig::new(url);
    cfg.flush = Duration::from_millis(10);
    let edge =
        Edge::spawn_with(Recorder::new(Some(b"k"), "test-router/1.0"), cfg, options).unwrap();
    (edge, release)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_full_queue_drops_and_counts_and_never_waits() {
    let (url, got) = collector().await;
    let (edge, release) = paused(&url, 4, 1.0);
    let taken: Vec<bool> = (0..10).map(|i| edge.record(turn(i))).collect();
    assert_eq!(taken.iter().filter(|t| **t).count(), 4);
    assert_eq!(edge.work().dropped, 6);
    assert_eq!(edge.stats().dropped, 6);
    assert_eq!(edge.work().waiting, 4);
    drop(release);
    edge.close(Duration::from_secs(5)).await;
    assert_eq!(got.lock().unwrap().len(), 4);
    assert_eq!(edge.work().built, 4);
}

#[tokio::test(flavor = "multi_thread")]
async fn past_the_mark_some_turns_are_shed_with_their_rate_and_the_rest_are_judged() {
    let (url, got) = collector().await;
    let (edge, release) = paused(&url, 10, 0.5);
    for i in 0..10 {
        assert!(edge.record(turn(i)));
    }
    drop(release);
    edge.close(Duration::from_secs(5)).await;
    let records = got.lock().unwrap().clone();
    assert_eq!(records.len(), 10, "every turn is a record: judged or shed");
    let work = edge.work();
    assert_eq!(work.built + work.shed, 10);
    // The first turn was taken with the queue full (rate 1: always shed); the last five below the mark (never).
    let first = records.iter().find(|r| r["request_id"] == "req-0").unwrap();
    assert_eq!(first["shed"], 1.0);
    assert!(first["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .all(|b| b["role"] == "carrier"));
    assert_eq!(
        first["usage"]["cache_read_input_tokens"], 900,
        "the cheap facts are kept"
    );
    assert_eq!(first["model"], "claude-haiku-5-5-20261001");
    assert_eq!(first["session_id"], "conv-1");
    assert!(first["blocks"][0]["volatile"]
        .as_array()
        .unwrap()
        .contains(&Value::from("team:search")));
    for i in 5..10 {
        let r = records
            .iter()
            .find(|r| r["request_id"] == format!("req-{i}"))
            .unwrap();
        assert!(r.get("shed").is_none(), "req-{i} was judged");
        assert!(!r["blocks"].as_array().unwrap().is_empty());
    }
    assert!(work.shed >= 1 && work.built >= 5, "{work:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn optional_sent_work_is_skipped_under_load() {
    let (url, _got) = collector().await;
    let (edge, release) = paused(&url, 4, 0.5);
    let req = Request::new(
        Provider::Anthropic,
        Api::Chat,
        request_body(0),
        100.0,
        "req-0",
    );
    assert!(edge.sent(req));
    for i in 0..3 {
        assert!(edge.record(turn(i)));
    }
    drop(release);
    edge.close(Duration::from_secs(5)).await;
    assert_eq!(edge.work().hints_skipped, 1);
}

#[test]
fn the_edge_needs_no_runtime_of_the_gateways() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let (url, got) = rt.block_on(collector());
    // Started outside any runtime: the sender has a thread and runtime of its own.
    let mut cfg = SenderConfig::new(&url);
    cfg.flush = Duration::from_millis(10);
    let edge = Edge::spawn(Recorder::new(Some(b"k"), "test-router/1.0"), cfg).unwrap();
    assert!(edge.record(turn(0)));
    rt.block_on(edge.close(Duration::from_secs(5)));
    assert_eq!(got.lock().unwrap().len(), 1);
    assert_eq!(edge.stats().sent, 1);
}

#[test]
fn the_thread_hook_sees_every_thread_of_the_edge() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let kept = seen.clone();
    let options = Options {
        builders: 2,
        on_thread_start: Some(Arc::new(move |name: &str| {
            kept.lock().unwrap().push(name.to_string())
        })),
        ..Options::default()
    };
    let edge = Edge::spawn_with(
        Recorder::new(None, "t/1"),
        SenderConfig::new("http://127.0.0.1:9"),
        options,
    )
    .unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(edge.close(Duration::from_millis(200)));
    let mut names = seen.lock().unwrap().clone();
    names.sort();
    assert_eq!(
        names,
        [
            "prefixwise-edge-build-0",
            "prefixwise-edge-build-1",
            "prefixwise-edge-send"
        ]
    );
}

fn fixed() -> Recorder {
    Recorder::with_salt(
        Some(b"k"),
        "t/1",
        SegmentSalt {
            key: vec![7; 32],
            id: "0123456789abcdef".into(),
        },
    )
}

#[test]
fn a_turn_built_from_what_sent_read_is_the_turn_built_from_its_body() {
    // As bytes, the body `sent` read is kept for the build; as this crate's value (keys in their order) it is read
    // again. The records are the same.
    let as_bytes = fixed();
    let as_value = fixed();
    for (r, body) in [
        (
            &as_bytes,
            prefixwise_edge::json::Body::from(request_body(1)),
        ),
        (
            &as_value,
            prefixwise_edge::json::Body::from(
                prefixwise_edge::json::from_slice(&request_body(1)).unwrap(),
            ),
        ),
    ] {
        r.sent(
            &Request::new(Provider::Anthropic, Api::Chat, body, 100.0, "req-1")
                .header("x-prefixwise-session-id", "conv-1")
                .header("x-prefixwise-team", "search"),
        );
    }
    let t = turn(1);
    let mut a = as_bytes.build(&t);
    let mut b = as_value.build(&t);
    a.done_at = 0.0;
    b.done_at = 0.0;
    assert_eq!(a.to_wire_string(), b.to_wire_string());
    assert!(!a.blocks.is_empty());
}

#[test]
fn a_build_after_sent_does_not_read_the_body_again() {
    // The turn's body is not read when `sent` kept what it read: a turn carrying other bytes still gets the
    // request's blocks (a gateway hands in the same request; this only shows the body is not parsed twice).
    let r = fixed();
    r.sent(
        &Request::new(
            Provider::Anthropic,
            Api::Chat,
            request_body(1),
            100.0,
            "req-1",
        )
        .header("x-prefixwise-session-id", "conv-1")
        .header("x-prefixwise-team", "search"),
    );
    let mut t = turn(1);
    t.body = Bytes::from_static(b"not json").into();
    assert_eq!(r.build(&t).blocks.len(), 2);
    // Without `sent`, the body is read when the turn is built.
    let mut t = turn(2);
    t.body = Bytes::from_static(b"not json").into();
    assert!(fixed().build(&t).blocks.is_empty());
}

/// OpenHands' root conversation names a shed turn's session and task too, from the header, as on a judged
/// turn (#264): after Claude Code's ids, before the client's x-session-id; Prefixwise's own headers still win.
#[test]
fn a_shed_turn_takes_openhands_root_conversation_as_its_session_and_task() {
    let t = Turn::new(
        Provider::OpenAi,
        Api::Chat,
        request_body(0), // never read: a shed turn reads the headers
        Response::new(200, Bytes::from_static(ANSWER)),
        100.0,
        101.0,
    )
    .header("x-openhands-root-session-id", "oh-root-1")
    .header("x-session-id", "routing-key");
    let rec = fixed().shed(&t, 0.5);
    assert_eq!(
        (
            rec.session_id.as_str(),
            rec.task_id.as_deref(),
            rec.session_shared
        ),
        ("oh-root-1", Some("oh-root-1"), false)
    );
    let t = t
        .header("x-prefixwise-session-id", "conv-1")
        .header("x-prefixwise-task-id", "task-9");
    let rec = fixed().shed(&t, 0.5);
    assert_eq!(
        (rec.session_id.as_str(), rec.task_id.as_deref()),
        ("conv-1", Some("task-9"))
    );
}

#[test]
fn a_streamed_turns_time_to_first_byte_travels_on_a_judged_turn_only() {
    let ttft_of = |rec: &prefixwise_edge::TurnRecord| -> Vec<String> {
        let wire: Value = serde_json::from_str(&rec.to_wire_string()).unwrap();
        assert!(wire.get("ttft_ms").is_none()); // never a field: an older collector refuses those
        wire["blocks"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|b| b["volatile"].as_array().unwrap().iter())
            .filter_map(|v| {
                v.as_str()
                    .filter(|v| v.starts_with("ttft:"))
                    .map(String::from)
            })
            .collect()
    };
    let mut t = turn(1);
    t.first_byte_ms = Some(412.9);
    // Not a stream: an answer sent whole has no first bytes of its own.
    assert_eq!(fixed().build(&t).ttft_ms, None);
    t.body = prefixwise_edge::json::from_slice(
        &serde_json::to_vec(
            &serde_json::json!({"model": "claude-haiku-5-5", "stream": true,
            "messages": [{"role": "user", "content": "hi"}]}),
        )
        .unwrap(),
    )
    .unwrap()
    .into();
    let rec = fixed().build(&t);
    assert_eq!(rec.ttft_ms, Some(412)); // whole milliseconds, cut
    assert_eq!(ttft_of(&rec), ["ttft:412"]);
    assert!(ttft_of(&fixed().shed(&t, 0.5)).is_empty()); // a shed turn has no verdict to set it beside
    for bad in [f64::NAN, -1.0, f64::INFINITY] {
        t.first_byte_ms = Some(bad);
        assert_eq!(fixed().build(&t).ttft_ms, None);
    }
}

#[test]
fn a_requests_tag_travels_on_a_judged_turn_and_on_a_shed_one() {
    for (tag, kept) in [("prompt-v2", true), ("two words", false)] {
        let mut t = turn(1);
        t.headers.push(("X-Prefixwise-Tag".into(), tag.into()));
        for rec in [fixed().build(&t), fixed().shed(&t, 0.5)] {
            assert_eq!(rec.tag.as_deref(), kept.then_some(tag));
            let wire: Value = serde_json::from_str(&rec.to_wire_string()).unwrap();
            assert!(wire.get("tag").is_none()); // never a field: an older collector refuses those
            let carried = wire["blocks"][0]["volatile"]
                .as_array()
                .unwrap()
                .contains(&Value::from(format!("tag:{tag}")));
            assert_eq!(carried, kept);
        }
    }
}

#[test]
fn a_shed_record_reads_only_the_answer_and_the_headers() {
    let mut t = turn(3);
    t.body = Bytes::from_static(b"not json either").into();
    let rec = fixed().shed(&t, 0.25);
    assert_eq!(rec.shed, Some(0.25));
    assert!(rec.blocks.is_empty());
    assert_eq!(rec.model, "claude-haiku-5-5-20261001");
    assert_eq!(
        (rec.session_id.as_str(), rec.team.as_deref()),
        ("conv-1", Some("search"))
    );
    let wire: Value = serde_json::from_str(&rec.to_wire_string()).unwrap();
    assert_eq!(wire["shed"], 0.25);
    assert_eq!(wire["blocks"][0]["role"], "carrier");
    // A failed turn is a failure record, not a shed one.
    let mut t = turn(4);
    t.response = Response::new(
        529,
        Bytes::from_static(b"{\"error\":{\"type\":\"overloaded_error\"}}"),
    );
    let rec = fixed().shed(&t, 0.25);
    assert_eq!(
        (rec.shed, rec.error.as_deref()),
        (None, Some("overloaded_error"))
    );
}

/// A request carrying Claude Code's compaction summary, as bytes (so `sent` keeps what it read for the build).
fn summary_turn(i: usize, status: u16) -> (Request, Turn) {
    let body = Bytes::from(
        "{\"model\":\"claude-haiku-5-5\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"This session \
         is being continued from a previous conversation that ran out of context. Summary: fixed the parser.\"}]}",
    );
    let answer = if status < 400 {
        Bytes::from_static(ANSWER)
    } else {
        Bytes::from_static(
            b"{\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"busy\"}}",
        )
    };
    let rid = format!("req-{i}");
    let req = Request::new(
        Provider::Anthropic,
        Api::Chat,
        body.clone(),
        100.0 + i as f64,
        &rid,
    )
    .header("x-prefixwise-session-id", "conv-1");
    let mut t = Turn::new(
        Provider::Anthropic,
        Api::Chat,
        body,
        Response::new(status, answer),
        100.0 + i as f64,
        101.0 + i as f64,
    )
    .header("x-prefixwise-session-id", "conv-1");
    t.request_id = Some(rid);
    (req, t)
}

#[test]
fn a_compaction_retried_while_the_first_is_in_flight_is_the_compaction_too() {
    // From the review of #358: the client timed out and sent the compaction request again before the first one's
    // 529 came back. The retry, judged at its send (its body kept from `sent`), is the compaction, not a history
    // edit; once it is answered the next request is not.
    let r = fixed();
    let (first_req, first) = summary_turn(1, 529);
    let (retry_req, retry) = summary_turn(2, 200);
    r.sent(&first_req);
    r.sent(&retry_req);
    assert!(r.build(&first).compaction_event);
    assert!(r.build(&retry).compaction_event);
    let (next_req, next) = summary_turn(3, 200);
    r.sent(&next_req);
    assert!(!r.build(&next).compaction_event);
}

#[test]
fn the_turn_sent_before_the_compaction_turn_is_built_is_no_compaction() {
    // From the review of #358: a host builds a turn once the client has the answer, so the next turn's `sent` can
    // come before the compaction turn's build, while its summary is still in flight. The next turn was sent after
    // the compaction was answered, so it is compared as usual, not excused as the compaction's rewrite.
    let r = fixed();
    let (compaction_req, compaction) = summary_turn(1, 200); // sent at 101, answered at 102
    let (next_req, next) = summary_turn(3, 200); // sent at 103
    r.sent(&compaction_req);
    r.sent(&next_req);
    assert!(r.build(&compaction).compaction_event);
    assert!(!r.build(&next).compaction_event);
}

/// A turn of the conversation that carries its summary, sent at `sent` and answered a second later.
fn summary_turn_at(i: usize, sent: f64) -> (Request, Turn) {
    let (mut req, mut t) = summary_turn(i, 200);
    req.sent_at = sent;
    (t.sent_at, t.done_at) = (sent, sent + 1.0);
    (req, t)
}

#[test]
fn a_compaction_turn_shed_under_load_leaves_the_next_turn_the_compaction() {
    // #391: a shed turn is not judged, so the next turn is compared with the one before the compaction, and its prompt
    // holds the rewrite. It is the compaction, not a history edit counted as waste; the turn after it is not.
    let r = fixed();
    let (req, compaction) = summary_turn_at(1, 101.0);
    r.sent(&req);
    assert_eq!(r.shed(&compaction, 0.5).shed, Some(0.5));
    let (req, next) = summary_turn_at(2, 103.0);
    r.sent(&req);
    assert!(r.build(&next).compaction_event);
    let (req, after) = summary_turn_at(3, 105.0);
    r.sent(&req);
    assert!(!r.build(&after).compaction_event);
}

/// The compaction flags of the turns that reached the collector, by request id.
fn flags(got: &Mutex<Vec<Value>>) -> std::collections::BTreeMap<String, bool> {
    let flag = |r: &Value| r["compaction_event"].as_bool().unwrap_or(false);
    let got = got.lock().unwrap();
    got.iter()
        .map(|r| (r["request_id"].as_str().unwrap().to_string(), flag(r)))
        .collect()
}

async fn until(what: &str, done: impl Fn() -> bool) {
    for _ in 0..500 {
        if done() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("never: {what}");
}

/// An edge whose compaction turn is dropped (its answer is over the limit), after its `sent` was read or, with
/// `overtaken`, while it is still in the queue. The next turns come over ten minutes later (UPSTREAM_TIMEOUT).
async fn after_a_dropped_compaction_turn(overtaken: bool) {
    let (url, got) = collector().await;
    let (release, gate) = mpsc::channel::<()>();
    let gate = Arc::new(Mutex::new(gate));
    let options = Options {
        shed_from: 1.0,
        limits: prefixwise_edge::Limits {
            max_body_bytes: 4096,
            ..Default::default()
        },
        on_thread_start: Some(Arc::new(move |name: &str| {
            if name.starts_with("prefixwise-edge-build") {
                let _ = gate.lock().unwrap().recv();
            }
        })),
        ..Options::default()
    };
    let mut cfg = SenderConfig::new(&url);
    cfg.flush = Duration::from_millis(10);
    let edge = Edge::spawn_with(fixed(), cfg, options).unwrap();
    let mut release = Some(release);
    if !overtaken {
        release.take();
    }
    let (req, mut compaction) = summary_turn_at(1, 101.0);
    compaction.response = Response::new(200, Bytes::from(vec![b' '; 5000]));
    assert!(edge.sent(req));
    if !overtaken {
        until("the sent is read", || edge.work().waiting == 0).await;
    }
    assert!(!edge.record(compaction));
    let (req, next) = summary_turn_at(2, 761.0);
    assert!(edge.sent(req));
    assert!(edge.record(next));
    let (req, after) = summary_turn_at(3, 763.0);
    assert!(edge.sent(req));
    assert!(edge.record(after));
    drop(release);
    edge.close(Duration::from_secs(5)).await;
    assert_eq!(
        flags(&got),
        [("req-2".to_string(), true), ("req-3".to_string(), false)].into()
    );
    assert_eq!(edge.work().dropped, 1);
    assert_eq!(edge.work().hints_skipped, u64::from(overtaken));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_dropped_compaction_turn_leaves_the_next_turn_the_compaction_however_late() {
    // #391: its summary stayed in flight, and was taken as answered ten minutes after its send, so a later turn was
    // a history edit counted as waste.
    after_a_dropped_compaction_turn(false).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_dropped_compaction_turn_is_let_go_of_when_its_sent_is_still_queued() {
    after_a_dropped_compaction_turn(true).await;
}
