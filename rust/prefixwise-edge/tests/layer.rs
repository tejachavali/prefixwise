//! The tower layer around a provider call: the request and response pass through unchanged, and the call is
//! recorded once, with the body that was sent and the usage that came back.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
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
}

#[tokio::test]
async fn a_provider_call_passes_through_unchanged_and_is_recorded_once() {
    let (url, records) = collector().await;
    let mut cfg = SenderConfig::new(&url);
    cfg.flush = Duration::from_millis(10);
    let edge = Arc::new(Edge::spawn(Recorder::new(Some(b"k"), "test-router/1.0"), cfg).unwrap());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_by_provider = seen.clone();
    let provider = service_fn(move |req: http::Request<Bytes>| {
        let seen = seen_by_provider.clone();
        async move {
            seen.lock()
                .unwrap()
                .push((req.headers().clone(), req.body().clone()));
            let body = json!({"id": "msg_1", "model": "claude-sonnet-5-5", "type": "message",
                              "usage": {"input_tokens": 10, "cache_read_input_tokens": 1900,
                                        "cache_creation_input_tokens": 0, "output_tokens": 5}});
            Ok::<_, std::convert::Infallible>(
                http::Response::builder()
                    .status(200)
                    .body(Bytes::from(body.to_string()))
                    .unwrap(),
            )
        }
    });
    let mut svc = EdgeLayer::new(edge.clone()).layer(provider);
    let sent = json!({"model": "claude-sonnet-5-5", "max_tokens": 8, "system": "Be brief.",
                      "messages": [{"role": "user", "content": "hi"}]});
    let mut req = http::Request::builder()
        .method("POST")
        .uri("https://api.anthropic.com/v1/messages")
        .header("x-api-key", "sk-ant-test")
        .body(Bytes::from(sent.to_string()))
        .unwrap();
    req.extensions_mut().insert(
        Identity::default()
            .with("x-prefixwise-session-id", "conv-1")
            .with("x-prefixwise-team", "search"),
    );
    let resp = svc.ready().await.unwrap().call(req).await.unwrap();
    assert_eq!(resp.status(), 200);
    assert!(String::from_utf8_lossy(resp.body()).contains("msg_1"));
    {
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(
            seen[0].1,
            Bytes::from(sent.to_string()),
            "the body reached the provider unchanged"
        );
        assert!(
            seen[0].0.get("x-prefixwise-session-id").is_none(),
            "identity is not forwarded"
        );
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
    let edge = Arc::new(Edge::spawn(Recorder::new(None, "t/1"), SenderConfig::new(&url)).unwrap());
    let provider = service_fn(|_req: http::Request<Bytes>| async {
        Ok::<_, std::convert::Infallible>(http::Response::new(Bytes::from_static(
            b"{\"data\": []}",
        )))
    });
    let mut svc = EdgeLayer::new(edge.clone()).layer(provider);
    let req = http::Request::builder()
        .uri("/v1/models")
        .body(Bytes::new())
        .unwrap();
    svc.ready().await.unwrap().call(req).await.unwrap();
    edge.close(Duration::from_secs(2)).await;
    assert!(records.lock().unwrap().is_empty());
    assert_eq!(edge.stats().queued, 0);
}

#[tokio::test]
async fn a_streamed_answer_is_recorded_from_its_events() {
    let (url, records) = collector().await;
    let mut cfg = SenderConfig::new(&url);
    cfg.flush = Duration::from_millis(10);
    let edge = Arc::new(Edge::spawn(Recorder::new(None, "t/1"), cfg).unwrap());
    let stream = concat!(
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_s\",\"model\":\"claude-sonnet-5-5\",",
        "\"usage\":{\"input_tokens\":3,\"cache_read_input_tokens\":2000,\"cache_creation_input_tokens\":0,\"output_tokens\":1}}}\n\n",
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":12}}\n\n",
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
    );
    let provider = service_fn(move |_req: http::Request<Bytes>| async move {
        Ok::<_, std::convert::Infallible>(
            http::Response::builder()
                .header("content-type", "text/event-stream")
                .body(Bytes::from_static(stream.as_bytes()))
                .unwrap(),
        )
    });
    let mut svc = EdgeLayer::new(edge.clone()).layer(provider);
    let body = json!({"model": "claude-sonnet-5-5", "stream": true, "messages": [{"role": "user", "content": "hi"}]});
    let req = http::Request::builder()
        .uri("/v1/messages")
        .body(Bytes::from(body.to_string()))
        .unwrap();
    let resp = svc.ready().await.unwrap().call(req).await.unwrap();
    assert_eq!(
        resp.body(),
        &Bytes::from_static(stream.as_bytes()),
        "the stream reaches the client unchanged"
    );
    edge.close(Duration::from_secs(5)).await;
    let records = records.lock().unwrap();
    assert_eq!(records.len(), 1);
    assert_eq!(records[0]["response_id"], "msg_s");
    assert_eq!(records[0]["usage"]["output_tokens"], 12);
    assert_eq!(records[0]["usage"]["cache_read_input_tokens"], 2000);
    assert_eq!(records[0]["error"], Value::Null);
}
