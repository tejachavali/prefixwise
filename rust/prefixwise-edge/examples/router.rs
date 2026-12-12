//! A gateway's provider call with the edge around it: reqwest wrapped in `tower::service_fn`, under `EdgeLayer`.
//!
//!     cargo run --example router --features tower -- <provider base URL> <collector URL> <turns.json>
//!
//! `turns.json` is a list of `{"session": "...", "body": {...}}`: each body is sent, in order, to
//! `<provider>/v1/messages` (the provider's key from `ANTHROPIC_API_KEY`, if set), and each call is recorded and
//! sent to the collector. The end-to-end check (rust/prefixwise-edge/e2e.py) drives it against a scripted provider.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use prefixwise_edge::layer::{EdgeLayer, Identity};
use prefixwise_edge::{Edge, Recorder, SenderConfig};
use serde_json::Value;
use tower::{service_fn, Layer, Service, ServiceExt};

type BoxError = Box<dyn std::error::Error + Send + Sync>;

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), BoxError> {
    let args: Vec<String> = std::env::args().collect();
    let [_, provider_url, collector_url, turns_path] = &args[..] else {
        eprintln!("usage: router <provider base URL> <collector URL> <turns.json>");
        std::process::exit(2);
    };
    let turns: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(turns_path)?)?;

    // One edge per process: the per-install key (shared with the collector's other edges) and this gateway's name.
    let key = std::env::var("PREFIXWISE_HMAC_KEY").ok();
    let recorder = Recorder::new(key.as_deref().map(str::as_bytes), "example-router/0.1.0");
    let mut config = SenderConfig::new(collector_url);
    config.token = std::env::var("PREFIXWISE_COLLECTOR_TOKEN").ok();
    let edge = Arc::new(Edge::spawn(recorder, config)?);

    // The provider client: whatever the gateway already uses, as a service of whole bodies.
    let client = reqwest::Client::new();
    let provider = service_fn(move |req: http::Request<Bytes>| {
        let client = client.clone();
        async move {
            let (parts, body) = req.into_parts();
            let resp = client
                .request(parts.method, parts.uri.to_string())
                .headers(parts.headers)
                .body(body)
                .send()
                .await?;
            let mut out = http::Response::builder().status(resp.status());
            for (k, v) in resp.headers() {
                out = out.header(k, v);
            }
            Ok::<_, BoxError>(out.body(resp.bytes().await?)?)
        }
    });
    // The layer goes around the provider call: the body it sees is the one the provider receives.
    let mut service = EdgeLayer::new(edge.clone()).layer(provider);

    for turn in &turns {
        let mut req = http::Request::builder()
            .method("POST")
            .uri(format!(
                "{}/v1/messages",
                provider_url.trim_end_matches('/')
            ))
            .header("content-type", "application/json")
            .header("anthropic-version", "2023-06-01")
            .header(
                "x-api-key",
                std::env::var("ANTHROPIC_API_KEY").unwrap_or_else(|_| "sk-ant-test-example".into()),
            )
            .body(Bytes::from(serde_json::to_vec(&turn["body"])?))?;
        let session = turn["session"].as_str().unwrap_or("example");
        req.extensions_mut()
            .insert(Identity::default().with("x-prefixwise-session-id", session));
        let resp = service.ready().await?.call(req).await?;
        println!(
            "{} {}",
            resp.status(),
            String::from_utf8_lossy(resp.body())
                .chars()
                .take(120)
                .collect::<String>()
        );
        // A turn's record must reach the collector before the next turn's (the Python edge's order, too).
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    edge.close(Duration::from_secs(10)).await;
    let stats = edge.stats();
    println!(
        "records: queued {} sent {} dropped {}",
        stats.queued, stats.sent, stats.dropped
    );
    Ok(())
}
