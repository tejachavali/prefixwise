//! A tower [`Layer`] that records the **outbound provider call** (feature `tower`).
//!
//! Put it around the service that sends a request to the provider, never around the gateway's inbound route: a
//! router translates bodies (an OpenAI request in, an Anthropic request out), adds or moves cache markers and
//! picks the model, and only the body the provider receives is what its cache sees.
//!
//! ```text
//! client ──> axum route ──> router logic (translate, pick provider) ──> [EdgeLayer] ──> provider client ──> API
//!                                                                         ^ here: the body as sent upstream
//! ```
//!
//! The wrapped service takes and returns whole bodies (`http::Request<Bytes>` to `http::Response<Bytes>`): wrap
//! your reqwest call in `tower::service_fn` (see `examples/router.rs`). A streamed answer is read from the whole
//! body when it is `text/event-stream`; a gateway that relays a stream chunk by chunk records it with
//! [`crate::StreamReader`] and [`crate::Edge::record`] instead.
//!
//! The API is told by the request path: `/v1/messages` (Anthropic), `/v1/chat/completions` and `/v1/responses`
//! (OpenAI), with any prefix before them. Other calls pass through unrecorded. The request and the response are
//! passed through unchanged; recording happens after the response is in hand, in the background.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Instant, SystemTime};

use bytes::Bytes;
use serde_json::Value;
use tower::{Layer, Service};

use crate::{unix_seconds, Api, Edge, Provider, Response, StreamReader, Turn};

/// Identity a gateway knows for a request and the provider is not sent: the session, agent, task and owner, as
/// Prefixwise's own header names (`x-prefixwise-session-id`, `x-prefixwise-team`, ...). Insert it into the
/// request's extensions; the layer reads it and does not forward it.
#[derive(Clone, Debug, Default)]
pub struct Identity(pub Vec<(String, String)>);

impl Identity {
    pub fn with(mut self, header: &str, value: &str) -> Identity {
        self.0
            .push((header.to_ascii_lowercase(), value.to_string()));
        self
    }
}

/// Which provider API a path is, by its end.
pub fn api_of_path(path: &str) -> Option<(Provider, Api)> {
    let path = path.trim_end_matches('/');
    if path.ends_with("/messages") {
        Some((Provider::Anthropic, Api::Chat))
    } else if path.ends_with("/chat/completions") {
        Some((Provider::OpenAi, Api::Chat))
    } else if path.ends_with("/responses") {
        Some((Provider::OpenAi, Api::Responses))
    } else {
        None
    }
}

/// Records each provider call of the wrapped service with an [`Edge`].
#[derive(Clone)]
pub struct EdgeLayer {
    edge: Arc<Edge>,
}

impl EdgeLayer {
    pub fn new(edge: Arc<Edge>) -> EdgeLayer {
        EdgeLayer { edge }
    }
}

impl<S> Layer<S> for EdgeLayer {
    type Service = EdgeService<S>;

    fn layer(&self, inner: S) -> EdgeService<S> {
        EdgeService {
            inner,
            edge: self.edge.clone(),
        }
    }
}

#[derive(Clone)]
pub struct EdgeService<S> {
    inner: S,
    edge: Arc<Edge>,
}

impl<S> Service<http::Request<Bytes>> for EdgeService<S>
where
    S: Service<http::Request<Bytes>, Response = http::Response<Bytes>> + Send + 'static,
    S::Future: Send + 'static,
    S::Error: Send + 'static,
{
    type Response = http::Response<Bytes>;
    type Error = S::Error;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut req: http::Request<Bytes>) -> Self::Future {
        let kind = api_of_path(req.uri().path());
        let identity = req.extensions_mut().remove::<Identity>();
        let seen = kind.and_then(|(provider, api)| {
            let body: Value = serde_json::from_slice(req.body()).ok()?;
            let mut headers: Vec<(String, String)> = req
                .headers()
                .iter()
                .filter_map(|(k, v)| {
                    v.to_str()
                        .ok()
                        .map(|v| (k.as_str().to_string(), v.to_string()))
                })
                .collect();
            headers.extend(identity.map(|i| i.0).unwrap_or_default());
            Some((provider, api, body, headers))
        });
        let (sent_at, started) = (unix_seconds(SystemTime::now()), Instant::now());
        let future = self.inner.call(req);
        let edge = self.edge.clone();
        Box::pin(async move {
            let result = future.await;
            if let Some((provider, api, body, headers)) = seen {
                let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
                let response = match &result {
                    Ok(resp) => read_response(provider, api, resp),
                    // The provider was not reached: recorded as the Python edge records it (a 502 of its own).
                    Err(_) => Response::failed(502, "prefixwise_proxy_error"),
                };
                let mut turn = Turn::new(
                    provider,
                    api,
                    body,
                    response,
                    sent_at,
                    unix_seconds(SystemTime::now()),
                );
                turn.headers = headers;
                turn.latency_ms = Some(latency_ms);
                edge.record(turn);
            }
            result
        })
    }
}

fn read_response(provider: Provider, api: Api, resp: &http::Response<Bytes>) -> Response {
    let status = resp.status().as_u16();
    let streamed = resp
        .headers()
        .get(http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("text/event-stream"));
    if streamed && status < 400 {
        let mut reader = StreamReader::new(provider, api);
        reader.feed(resp.body());
        return reader.finish(status);
    }
    match serde_json::from_slice::<Value>(resp.body()) {
        Ok(payload) => Response::new(status, payload),
        Err(_) if status >= 400 => Response::new(status, Value::Null),
        // A 2xx whose body is not JSON was cut short (the Python edge's `upstream_dropped`).
        Err(_) => Response::failed(status, "upstream_dropped"),
    }
}
