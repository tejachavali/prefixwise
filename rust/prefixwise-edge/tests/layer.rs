//! The tower layer around a provider call: the request and response pass through unchanged, and the call is
//! recorded once, with the body that was sent and the usage that came back.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use prefixwise_edge::layer::{api_of_path, EdgeLayer, Identity};
use prefixwise_edge::{Api, Edge, Provider, Recorder, SenderConfig};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tower::{service_fn, Layer, Service, ServiceExt};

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
                    buf.extend_from_slice(&chunk[..n]);
                    if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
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
                        kept.lock()
                            .unwrap()
                            .extend(body["records"].as_array().unwrap().iter().cloned());
                        let reply = "{\"accepted\": 1, \"duplicates\": 0, \"rejected\": []}";
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\ncontent-length: {}\r\n\r\n{reply}",
                            reply.len()
                        );
                        sock.write_all(resp.as_bytes()).await.unwrap();
                        return;
                    }
                }
            });
        }
    });
    (url, got)
}

fn edge(url: &str) -> Arc<Edge> {
    let mut cfg = SenderConfig::new(url);
    cfg.flush = Duration::from_millis(10);
    Arc::new(Edge::spawn(Recorder::new(Some(b"k"), "test-router/1.0"), cfg).unwrap())
}

fn messages_request(body: &Value) -> http::Request<Bytes> {
    http::Request::builder()
        .method("POST")
        .uri("https://api.anthropic.com/v1/messages")
        .header("x-api-key", "sk-ant-test")
        .body(Bytes::from(body.to_string()))
        .unwrap()
}

#[test]
fn the_api_is_told_by_the_path() {
    assert_eq!(
        api_of_path("/v1/messages"),
        Some((Provider::Anthropic, Api::Chat))
    );
    assert_eq!(
        api_of_path("/anthropic/v1/messages"),
        Some((Provider::Anthropic, Api::Chat))
    );
    assert_eq!(
        api_of_path("/openai/v1/chat/completions"),
        Some((Provider::OpenAi, Api::Chat))
    );
    assert_eq!(
        api_of_path("/v1/responses"),
        Some((Provider::OpenAi, Api::Responses))
    );
    assert_eq!(api_of_path("/v1/models"), None);
    // OpenAI's Assistants API has messages of its own: not Anthropic's.
    assert_eq!(api_of_path("/v1/threads/thread_1/messages"), None);
}

#[tokio::test]
async fn a_provider_call_passes_through_unchanged_and_is_recorded_once() {
    let (url, records) = collector().await;
    let edge = edge(&url);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_by_provider = seen.clone();
    let provider = service_fn(move |req: http::Request<Bytes>| {
        let seen = seen_by_provider.clone();
        async move {
            let identity_forwarded = req.extensions().get::<Identity>().is_some();
            seen.lock().unwrap().push((
                req.headers().clone(),
                req.body().clone(),
                identity_forwarded,
            ));
            let body = json!({"id": "msg_1", "model": "claude-sonnet-5-5", "type": "message",
                              "usage": {"input_tokens": 10, "cache_read_input_tokens": 1900,
                                        "cache_creation_input_tokens": 0, "output_tokens": 5}});
            Ok::<_, std::convert::Infallible>(
                http::Response::builder()
                    .status(200)
                    .header("x-request-id", "r-1")
                    .body(Full::new(Bytes::from(body.to_string())))
                    .unwrap(),
            )
        }
    });
    let mut svc = EdgeLayer::new(edge.clone()).layer(provider);
    let sent = json!({"model": "claude-sonnet-5-5", "max_tokens": 8, "system": "Be brief.",
                      "messages": [{"role": "user", "content": "hi"}]});
    let mut req = messages_request(&sent);
    req.extensions_mut().insert(
        Identity::default()
            .with("x-prefixwise-session-id", "conv-1")
            .with("x-prefixwise-team", "search"),
    );
    let resp = svc.ready().await.unwrap().call(req).await.unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers()["x-request-id"], "r-1");
    let got = resp.into_body().collect().await.unwrap().to_bytes();
    assert!(String::from_utf8_lossy(&got).contains("msg_1"));
    {
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(
            seen[0].1,
            Bytes::from(sent.to_string()),
            "the body reached the provider unchanged"
        );
        assert!(!seen[0].2, "the Identity extension is not forwarded");
        assert!(seen[0].0.get("x-prefixwise-session-id").is_none());
    }
    edge.close(Duration::from_secs(5)).await;
    let records = records.lock().unwrap();
    assert_eq!(records.len(), 1);
    let r = &records[0];
    assert_eq!(r["session_id"], "conv-1");
    assert_eq!(r["provider"], "anthropic");
    assert_eq!(r["response_id"], "msg_1");
    assert_eq!(r["usage"]["cache_read_input_tokens"], 1900);
    assert_eq!(r["blocks"].as_array().unwrap().len(), 2);
    let tags = r["blocks"][0]["volatile"].as_array().unwrap();
    assert!(tags.contains(&json!("team:search")) && tags.contains(&json!("edge:test-router/1.0")));
    assert!(
        !r.to_string().contains("Be brief"),
        "no prompt text in the record"
    );
}

#[tokio::test]
async fn a_call_that_is_not_an_llm_api_passes_through_unrecorded() {
    let (url, records) = collector().await;
    let edge = edge(&url);
    let provider = service_fn(|_req: http::Request<Bytes>| async {
        Ok::<_, std::convert::Infallible>(http::Response::new(Full::new(Bytes::from_static(
            b"{\"data\": []}",
        ))))
    });
    let mut svc = EdgeLayer::new(edge.clone()).layer(provider);
    let req = http::Request::builder()
        .uri("/v1/models")
        .body(Bytes::new())
        .unwrap();
    let resp = svc.ready().await.unwrap().call(req).await.unwrap();
    resp.into_body().collect().await.unwrap();
    edge.close(Duration::from_secs(2)).await;
    assert!(records.lock().unwrap().is_empty());
    assert_eq!(edge.stats().queued, 0);
}

const STREAM: [&str; 3] = [
    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_s\",\"model\":\"claude-sonnet-5-5\",\"usage\":{\"input_tokens\":3,\"cache_read_input_tokens\":2000,\"cache_creation_input_tokens\":0,\"output_tokens\":1}}}\n\n",
    "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":12}}\n\n",
    "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
];

/// STREAM's chunks as a body, one frame per chunk; after the first, each waits for a permit from `go` (the test
/// decides when the next one comes).
struct Chunked {
    go: Arc<tokio::sync::Semaphore>,
    next: usize,
    waiting: Option<std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>>,
}

impl http_body::Body for Chunked {
    type Data = Bytes;
    type Error = std::convert::Infallible;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<http_body::Frame<Bytes>, Self::Error>>> {
        use std::task::Poll;
        if self.next >= STREAM.len() {
            return Poll::Ready(None);
        }
        if self.next > 0 {
            if self.waiting.is_none() {
                let go = self.go.clone();
                self.waiting = Some(Box::pin(
                    async move { go.acquire().await.unwrap().forget() },
                ));
            }
            if self
                .waiting
                .as_mut()
                .unwrap()
                .as_mut()
                .poll(cx)
                .is_pending()
            {
                return Poll::Pending;
            }
            self.waiting = None;
        }
        let chunk = STREAM[self.next];
        self.next += 1;
        Poll::Ready(Some(Ok(http_body::Frame::data(Bytes::from_static(
            chunk.as_bytes(),
        )))))
    }
}

fn streaming_provider(
    go: Arc<tokio::sync::Semaphore>,
) -> impl Service<
    http::Request<Bytes>,
    Response = http::Response<Chunked>,
    Error = std::convert::Infallible,
    Future = impl Send,
> + Clone {
    service_fn(move |_req: http::Request<Bytes>| {
        let go = go.clone();
        async move {
            let body = Chunked {
                go,
                next: 0,
                waiting: None,
            };
            Ok(http::Response::builder()
                .header("content-type", "text/event-stream")
                .body(body)
                .unwrap())
        }
    })
}

#[tokio::test]
async fn a_streamed_answer_streams_to_the_client_and_is_recorded_when_it_ends() {
    let (url, records) = collector().await;
    let edge = edge(&url);
    let go = Arc::new(tokio::sync::Semaphore::new(0));
    let mut svc = EdgeLayer::new(edge.clone()).layer(streaming_provider(go.clone()));
    let body = json!({"model": "claude-sonnet-5-5", "stream": true, "messages": [{"role": "user", "content": "hi"}]});
    let resp = svc
        .ready()
        .await
        .unwrap()
        .call(messages_request(&body))
        .await
        .unwrap();
    let mut body = resp.into_body();
    // The first chunk reaches the client while the provider has not sent the rest: nothing is buffered.
    let first = body.frame().await.unwrap().unwrap().into_data().unwrap();
    assert_eq!(first, Bytes::from_static(STREAM[0].as_bytes()));
    go.add_permits(2);
    let mut rest = Vec::new();
    while let Some(frame) = body.frame().await {
        rest.extend_from_slice(&frame.unwrap().into_data().unwrap());
    }
    assert_eq!(rest, [STREAM[1], STREAM[2]].concat().into_bytes());
    drop(body);
    edge.close(Duration::from_secs(5)).await;
    let records = records.lock().unwrap();
    assert_eq!(records.len(), 1);
    assert_eq!(records[0]["response_id"], "msg_s");
    assert_eq!(records[0]["usage"]["output_tokens"], 12);
    assert_eq!(records[0]["usage"]["cache_read_input_tokens"], 2000);
    assert_eq!(records[0]["error"], Value::Null);
    // The time to the answer's first bytes rides on the first block; the answer's end came later.
    let volatile = records[0]["blocks"][0]["volatile"].as_array().unwrap();
    let ttft: Vec<u64> = volatile
        .iter()
        .filter_map(|v| v.as_str()?.strip_prefix("ttft:")?.parse().ok())
        .collect();
    assert_eq!(ttft.len(), 1);
    assert!(ttft[0] as f64 <= records[0]["latency_ms"].as_f64().unwrap());
}

#[tokio::test]
async fn a_client_that_leaves_mid_stream_is_recorded_as_client_disconnected() {
    let (url, records) = collector().await;
    let edge = edge(&url);
    let go = Arc::new(tokio::sync::Semaphore::new(0));
    let mut svc = EdgeLayer::new(edge.clone()).layer(streaming_provider(go));
    let body = json!({"model": "claude-sonnet-5-5", "stream": true, "messages": [{"role": "user", "content": "hi"}]});
    let resp = svc
        .ready()
        .await
        .unwrap()
        .call(messages_request(&body))
        .await
        .unwrap();
    let mut body = resp.into_body();
    body.frame().await.unwrap().unwrap();
    drop(body); // the client went away after the first chunk
    edge.close(Duration::from_secs(5)).await;
    let records = records.lock().unwrap();
    assert_eq!(records.len(), 1);
    assert_eq!(records[0]["error"], "client_disconnected");
    assert_eq!(records[0]["status"], 499);
    assert_eq!(
        records[0]["usage"],
        json!({}),
        "partial usage is never recorded"
    );
}

#[tokio::test]
async fn a_call_sent_while_another_with_its_prefix_waits_has_a_fanout_age() {
    // Two sessions send the same tools and system; the second goes out before the first's answer began. The layer
    // tells the edge when each was sent and when its answer began, in the order it saw them.
    let (url, records) = collector().await;
    let edge = edge(&url);
    let provider = service_fn(|_req: http::Request<Bytes>| async {
        let body = json!({"id": "msg_1", "model": "claude-sonnet-5-5", "type": "message",
                          "usage": {"input_tokens": 10, "cache_read_input_tokens": 0,
                                    "cache_creation_input_tokens": 2400, "output_tokens": 5}});
        Ok::<_, std::convert::Infallible>(
            http::Response::builder()
                .status(200)
                .body(Full::new(Bytes::from(body.to_string())))
                .unwrap(),
        )
    });
    let mut svc = EdgeLayer::new(edge.clone()).layer(provider);
    let system = "You are a careful coding agent.\n".repeat(80);
    let body = json!({"model": "claude-sonnet-5-5", "max_tokens": 8,
                      "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                      "messages": [{"role": "user", "content": "hi"}]});
    let call = |session: &str| {
        let mut req = messages_request(&body);
        req.extensions_mut()
            .insert(Identity::default().with("x-prefixwise-session-id", session));
        req
    };
    let first = svc.ready().await.unwrap().call(call("a"));
    let second = svc.ready().await.unwrap().call(call("b")); // (sent: neither answer has begun)
    let (a, b) = tokio::join!(first, second);
    for resp in [a.unwrap(), b.unwrap()] {
        resp.into_body().collect().await.unwrap();
    }
    edge.close(Duration::from_secs(5)).await;
    let records = records.lock().unwrap();
    let by = |s: &str| {
        records
            .iter()
            .find(|r| r["session_id"] == s)
            .unwrap()
            .clone()
    };
    assert!(by("a")["facts"]["fanout_age"].is_null());
    assert!(by("b")["facts"]["fanout_age"]
        .as_f64()
        .is_some_and(|x| x >= 0.0));
}

#[tokio::test]
async fn a_call_dropped_before_the_provider_answers_is_recorded_and_not_left_in_flight() {
    let (url, records) = collector().await;
    let edge = edge(&url);
    let answer = Arc::new(Mutex::new(false));
    let answers = answer.clone();
    let provider = service_fn(move |_req: http::Request<Bytes>| {
        let answers = *answers.lock().unwrap();
        async move {
            if !answers {
                std::future::pending::<()>().await; // (this provider never answers the first call)
            }
            let body = json!({"id": "msg_2", "model": "claude-sonnet-5-5", "type": "message",
                              "usage": {"input_tokens": 10, "cache_read_input_tokens": 0,
                                        "cache_creation_input_tokens": 2400, "output_tokens": 5}});
            Ok::<_, std::convert::Infallible>(
                http::Response::builder()
                    .status(200)
                    .body(Full::new(Bytes::from(body.to_string())))
                    .unwrap(),
            )
        }
    });
    let mut svc = EdgeLayer::new(edge.clone()).layer(provider);
    let system = "You are a careful coding agent.\n".repeat(80);
    let body = json!({"model": "claude-sonnet-5-5", "max_tokens": 8,
                      "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                      "messages": [{"role": "user", "content": "hi"}]});
    let call = |session: &str| {
        let mut req = messages_request(&body);
        req.extensions_mut()
            .insert(Identity::default().with("x-prefixwise-session-id", session));
        req
    };
    let first = svc.ready().await.unwrap().call(call("a"));
    let gone = tokio::time::timeout(Duration::from_millis(50), first).await;
    assert!(
        gone.is_err(),
        "the provider never answered: the caller gave up"
    );
    *answer.lock().unwrap() = true;
    let resp = svc.ready().await.unwrap().call(call("b")).await.unwrap();
    resp.into_body().collect().await.unwrap();
    edge.close(Duration::from_secs(5)).await;
    let records = records.lock().unwrap();
    let by = |s: &str| {
        records
            .iter()
            .find(|r| r["session_id"] == s)
            .unwrap()
            .clone()
    };
    assert_eq!(by("a")["status"], 499);
    assert_eq!(by("a")["error"], "client_disconnected");
    assert!(
        by("b")["facts"]["fanout_age"].is_null(),
        "the dropped call is not in flight"
    );
}

fn small_edge(url: &str, max_body_bytes: usize) -> Arc<Edge> {
    let mut cfg = SenderConfig::new(url);
    cfg.flush = Duration::from_millis(10);
    let limits = prefixwise_edge::Limits {
        max_body_bytes,
        ..prefixwise_edge::Limits::default()
    };
    Arc::new(
        Edge::spawn_with_limits(Recorder::new(Some(b"k"), "test-router/1.0"), cfg, limits).unwrap(),
    )
}

#[tokio::test]
async fn a_body_over_the_limit_is_not_recorded_and_is_counted() {
    // As the Python proxy passes a body over PREFIXWISE_MAX_BODY_BYTES through unexamined: no record, a count.
    let (url, records) = collector().await;
    let edge = small_edge(&url, 4096);
    let answer = |n: usize| {
        let body = json!({"id": "msg_1", "model": "m", "type": "message",
                          "content": [{"type": "text", "text": "x".repeat(n)}],
                          "usage": {"input_tokens": 10, "output_tokens": 5}});
        move |_req: http::Request<Bytes>| {
            let body = body.clone();
            async move {
                Ok::<_, std::convert::Infallible>(
                    http::Response::builder()
                        .status(200)
                        .body(Full::new(Bytes::from(body.to_string())))
                        .unwrap(),
                )
            }
        }
    };
    let small =
        json!({"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]});
    let large = json!({"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "y".repeat(8000)}]});
    // a request over the limit
    let mut svc = EdgeLayer::new(edge.clone()).layer(service_fn(answer(10)));
    let resp = svc
        .ready()
        .await
        .unwrap()
        .call(messages_request(&large))
        .await
        .unwrap();
    resp.into_body().collect().await.unwrap();
    // an answer over the limit
    let mut svc = EdgeLayer::new(edge.clone()).layer(service_fn(answer(8000)));
    let resp = svc
        .ready()
        .await
        .unwrap()
        .call(messages_request(&small))
        .await
        .unwrap();
    let got = resp.into_body().collect().await.unwrap().to_bytes();
    assert!(
        got.len() > 8000,
        "the answer still reaches the client whole"
    );
    // a turn handed in by hand, its body over the limit
    let turn = prefixwise_edge::Turn::new(
        Provider::Anthropic,
        Api::Chat,
        large.to_string().into_bytes(),
        prefixwise_edge::Response::new(200, json!({"usage": {"input_tokens": 1}})),
        1.0,
        2.0,
    );
    assert!(!edge.record(turn));
    // and one within it, recorded
    let mut svc = EdgeLayer::new(edge.clone()).layer(service_fn(answer(10)));
    let resp = svc
        .ready()
        .await
        .unwrap()
        .call(messages_request(&small))
        .await
        .unwrap();
    resp.into_body().collect().await.unwrap();
    edge.close(Duration::from_secs(5)).await;
    assert_eq!(records.lock().unwrap().len(), 1);
    assert_eq!(edge.stats().dropped, 3);
}

#[tokio::test]
async fn turns_wait_to_be_built_only_up_to_the_queue_byte_limit() {
    let (url, _records) = collector().await;
    let limits = prefixwise_edge::Limits {
        max_body_bytes: 4096,
        queue_bytes: 1000,
    };
    let edge = Edge::spawn_with_limits(
        Recorder::new(Some(b"k"), "test-router/1.0"),
        SenderConfig::new(&url),
        limits,
    )
    .unwrap();
    let turn = |n: usize| {
        prefixwise_edge::Turn::new(
            Provider::Anthropic,
            Api::Chat,
            format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"{}"}}]}}"#,
                "z".repeat(n)
            )
            .into_bytes(),
            prefixwise_edge::Response::new(200, json!({"usage": {"input_tokens": 1}})),
            1.0,
            2.0,
        )
    };
    // one turn alone over the queue's limit (though within the body limit): refused and counted, never waited for
    assert!(!edge.record(turn(2000)));
    assert_eq!(edge.stats().dropped, 1);
    assert!(edge.record(turn(10)));
    edge.close(Duration::from_secs(5)).await;
}

/// An answer of `n` small chunks, streamed (an SSE answer is many small frames).
struct Chunks {
    left: usize,
}

impl http_body::Body for Chunks {
    type Data = Bytes;
    type Error = std::convert::Infallible;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<http_body::Frame<Bytes>, Self::Error>>> {
        if self.left == 0 {
            return std::task::Poll::Ready(None);
        }
        self.left -= 1;
        std::task::Poll::Ready(Some(Ok(http_body::Frame::data(Bytes::from_static(
            b"data: {\"type\":\"ping\"}\n\n",
        )))))
    }
}

#[tokio::test]
async fn a_long_stream_costs_the_request_path_time_linear_in_its_chunks() {
    // Each chunk is kept with a running total: 200,000 chunks (5 MB, under the limit) pass in a moment, where a sum
    // over the chunks kept on every chunk took 22 s in a release build.
    let (url, _records) = collector().await;
    let edge = edge(&url);
    let provider = service_fn(|_req: http::Request<Bytes>| async {
        Ok::<_, std::convert::Infallible>(
            http::Response::builder()
                .status(200)
                .header("content-type", "text/event-stream")
                .body(Chunks { left: 200_000 })
                .unwrap(),
        )
    });
    let mut svc = EdgeLayer::new(edge.clone()).layer(provider);
    let body = json!({"model": "m", "max_tokens": 8, "stream": true, "messages": [{"role": "user", "content": "hi"}]});
    let resp = svc
        .ready()
        .await
        .unwrap()
        .call(messages_request(&body))
        .await
        .unwrap();
    let start = std::time::Instant::now();
    let got = resp.into_body().collect().await.unwrap().to_bytes();
    let took = start.elapsed();
    assert_eq!(got.len(), 200_000 * "data: {\"type\":\"ping\"}\n\n".len());
    assert!(took < Duration::from_secs(3), "took {took:?}");
    edge.close(Duration::from_secs(10)).await;
}
