//! A gateway's provider call with the edge around it: reqwest wrapped in `tower::service_fn`, under `EdgeLayer`.
//!
//!     cargo run --example router --features tower -- <provider base URL> <collector URL> <turns.json>
//!
//! `turns.json` is a list of `{"session": "...", "body": {...}}`: each body is sent, in order, to
//! `<provider>/v1/messages` (the provider's key from `ANTHROPIC_API_KEY`, if set), and each call is recorded and
//! sent to the collector. The end-to-end check (`e2e.py` beside this crate) drives it against a scripted provider.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use http_body_util::BodyExt;
use prefixwise_edge::json::{self, Value};
use prefixwise_edge::layer::{EdgeLayer, Identity};
use prefixwise_edge::{Edge, Recorder, SenderConfig};
use tower::{service_fn, Layer, Service, ServiceExt};

type BoxError = Box<dyn std::error::Error + Send + Sync>;

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), BoxError> {
    let args: Vec<String> = std::env::args().collect();
    let [_, provider_url, collector_url, turns_path] = &args[..] else {
        eprintln!("usage: router <provider base URL> <collector URL> <turns.json>");
        std::process::exit(2);
    };
    // (read with the crate's JSON, which keeps each body's keys in the order the script wrote them)
    let turns: Value = json::from_str(&std::fs::read_to_string(turns_path)?)?;
    let turns: &[Value] = turns.as_array().map(Vec::as_slice).unwrap_or_default();

    // One edge per process: the per-install key (shared with the collector's other edges) and this gateway's name.
    let key = std::env::var("PREFIXWISE_HMAC_KEY").ok();
    let recorder = Recorder::new(key.as_deref().map(str::as_bytes), "example-router/0.1.0");
    let mut config = SenderConfig::new(collector_url);
    config.token = std::env::var("PREFIXWISE_COLLECTOR_TOKEN").ok();
    let edge = Arc::new(Edge::spawn(recorder, config)?);

    // The provider client: whatever the gateway already uses, as a service. Its answer's body is streamed through
    // as it comes (reqwest's body), so a streamed answer still streams to the client.
    let client = reqwest::Client::new();
    let provider = service_fn(move |req: http::Request<Bytes>| {
        let client = client.clone();
        async move {
            let req = reqwest::Request::try_from(req)?;
            let resp = client.execute(req).await?;
            Ok::<_, BoxError>(http::Response::<reqwest::Body>::from(resp))
        }
    });
    // The layer goes around the provider call: the body it sees is the one the provider receives.
    let mut service = EdgeLayer::new(edge.clone()).layer(provider);

    let result = drive(&mut service, provider_url, turns).await;
    // Every exit, an error included: what was recorded is still sent.
    edge.close(Duration::from_secs(10)).await;
    let stats = edge.stats();
    println!(
        "records: queued {} sent {} dropped {}",
        stats.queued, stats.sent, stats.dropped
    );
    result
}

async fn drive<S>(service: &mut S, provider_url: &str, turns: &[Value]) -> Result<(), BoxError>
where
    S: Service<http::Request<Bytes>, Error = BoxError>,
    S::Response: Into<http::Response<prefixwise_edge::layer::RecordingBody<reqwest::Body>>>,
{
    let key = std::env::var("ANTHROPIC_API_KEY").unwrap_or_else(|_| "sk-ant-test-example".into());
    for turn in turns {
        let mut req = http::Request::builder()
            .method("POST")
            .uri(format!(
                "{}/v1/messages",
                provider_url.trim_end_matches('/')
            ))
            .header("content-type", "application/json")
            .header("anthropic-version", "2023-06-01")
            .header("x-api-key", &key)
            .body(Bytes::from(turn["body"].to_string()))?;
        let session = turn["session"].as_str().unwrap_or("example");
        req.extensions_mut()
            .insert(Identity::default().with("x-prefixwise-session-id", session));
        let resp: http::Response<_> = service.ready().await?.call(req).await?.into();
        let status = resp.status();
        let body = resp.into_body().collect().await?.to_bytes(); // the client reads the answer to its end
        println!(
            "{status} {}",
            String::from_utf8_lossy(&body)
                .chars()
                .take(120)
                .collect::<String>()
        );
        // (No wait between turns: one builder thread and one sender queue keep the records in turn order.)
    }
    Ok(())
}
