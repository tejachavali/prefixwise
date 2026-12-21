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
//! The wrapped service takes a request with a whole body (`http::Request<Bytes>`: a router builds the provider's
//! body before it sends it) and may answer with any body (`http::Response<B>`, `B: http_body::Body<Data = Bytes>`:
//! `reqwest::Body`, axum's `Body`, `Full<Bytes>`). The answer passes through as it comes, chunk by chunk, so a
//! streamed answer still streams to the client. On the request path the layer only keeps references: the request
//! body (a `Bytes` clone), the request's headers and each chunk of the answer. Everything is read on the edge's
//! builder thread once the answer has ended: the JSON, or the stream's events.
//!
//! An answer whose body is dropped before it ended (the client left) is recorded as `client_disconnected` with
//! status 499 unless what arrived is already whole, as the Python edge records it; an error from the body is
//! `upstream_dropped`; a call the provider never answered (the service returned an error) is
//! `prefixwise_proxy_error` with status 502, and one dropped before the provider answered is `client_disconnected`.
//!
//! The API is told by the path: `/v1/messages` (Anthropic: `.../v1/messages` or exactly `/messages`),
//! `/chat/completions` and `/responses` (OpenAI), with any prefix. Other calls pass through unrecorded.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Instant, SystemTime};

use crate::json::Value;
use bytes::Bytes;
use http_body::{Body, Frame, SizeHint};
use tower::{Layer, Service};

use crate::handle::Job;
use crate::{
    random_uuid, unix_seconds, Api, Edge, Provider, Request, Response, StreamReader, Turn,
};

/// Identity a gateway knows for a request and the provider is not sent: the session, agent, task and owner, as
/// Prefixwise's own header names (`x-prefixwise-session-id`, `x-prefixwise-team`, ...). Insert it into the
/// request's extensions; the layer takes it out, and it is never forwarded.
#[derive(Clone, Debug, Default)]
pub struct Identity(pub Vec<(String, String)>);

impl Identity {
    pub fn with(mut self, header: &str, value: &str) -> Identity {
        self.0
            .push((header.to_ascii_lowercase(), value.to_string()));
        self
    }
}

/// Which provider API a path is, by its end. Anthropic's `/v1/messages` only (OpenAI's Assistants API has a
/// `/v1/threads/{id}/messages` of its own).
pub fn api_of_path(path: &str) -> Option<(Provider, Api)> {
    let path = path.trim_end_matches('/');
    if path.ends_with("/v1/messages") || path == "/messages" {
        Some((Provider::Anthropic, Api::Chat))
    } else if path.ends_with("/chat/completions") {
        Some((Provider::OpenAi, Api::Chat))
    } else if path.ends_with("/responses") {
        Some((Provider::OpenAi, Api::Responses))
    } else {
        None
    }
}

/// A provider call as it was sent, unread: read on the builder thread ([`Sent::into_request`]).
pub(crate) struct Sent {
    provider: Provider,
    api: Api,
    request: Bytes,
    headers: Vec<(String, String)>,
    sent_at: f64,
    request_id: String,
}

impl Sent {
    pub(crate) fn request_id(&self) -> &str {
        &self.request_id
    }

    /// None when the request body is not JSON.
    pub(crate) fn into_request(self) -> Option<Request> {
        let body: Value = crate::json::from_slice(&self.request).ok()?;
        let mut request = Request::new(
            self.provider,
            self.api,
            body,
            self.sent_at,
            &self.request_id,
        );
        request.headers = self.headers;
        Some(request)
    }
}

/// A provider call as the layer saw it, unread: read on the builder thread ([`Call::into_turn`]).
pub(crate) struct Call {
    provider: Provider,
    api: Api,
    request_id: String,
    request: Bytes,
    headers: Vec<(String, String)>,
    sent_at: f64,
    started: Instant,
    /// None: the provider was not reached (the service returned an error).
    status: Option<u16>,
    streamed: bool,
    chunks: Vec<Bytes>,
    /// The bytes of `chunks`, kept as they come (a sum over them on every chunk would be quadratic).
    kept: usize,
    /// The answer's body ended (false: dropped before its end).
    ended: bool,
    /// The answer's body failed.
    broken: bool,
    /// The answer passed the edge's limit (`Limits::max_body_bytes`): its chunks were let go, and the call is not
    /// recorded.
    too_large: bool,
    done_at: f64,
    latency_ms: f64,
    /// When the answer's first bytes passed (milliseconds after `started`).
    first_byte_ms: Option<f64>,
}

impl Call {
    /// The bytes it holds: its request and the answer kept so far.
    pub(crate) fn bytes(&self) -> usize {
        self.request.len() + self.kept
    }

    pub(crate) fn request_id(&self) -> &str {
        &self.request_id
    }

    pub(crate) fn into_request_id(self) -> String {
        self.request_id
    }

    /// The turn, read from the bytes; None when the request body is not JSON (not a turn to record).
    pub(crate) fn into_turn(self) -> Option<Turn> {
        let body: Value = crate::json::from_slice(&self.request).ok()?;
        Some(self.turn(body.into()))
    }

    /// The turn with its request body left unread (as bytes): for a turn shed under load, whose record reads only
    /// the answer.
    pub(crate) fn into_turn_unread(self) -> Option<Turn> {
        let body = crate::json::Body::Bytes(self.request.clone());
        Some(self.turn(body))
    }

    fn turn(self, body: crate::json::Body) -> Turn {
        let response = match self.status {
            None if self.broken => Response::failed(502, "prefixwise_proxy_error"),
            // (the call was dropped before the provider answered: the client left, a timeout above the layer)
            None => Response::failed(499, "client_disconnected"),
            Some(status) if self.broken => Response::failed(status, "upstream_dropped"),
            Some(status) if self.streamed && status < 400 => {
                let mut reader = StreamReader::new(self.provider, self.api);
                for chunk in &self.chunks {
                    reader.feed(chunk);
                }
                if !self.ended && !reader.complete() {
                    Response::failed(499, "client_disconnected")
                } else {
                    reader.finish(status)
                }
            }
            Some(status) => {
                let whole: Vec<u8> = self.chunks.concat();
                match crate::json::from_slice(&whole) {
                    Ok(payload) => Response::new(status, payload),
                    Err(_) if !self.ended => Response::failed(499, "client_disconnected"),
                    Err(_) if status >= 400 => Response::new(status, Value::Null),
                    // A 2xx whose body is not JSON was cut short (the Python edge's `upstream_dropped`).
                    Err(_) => Response::failed(status, "upstream_dropped"),
                }
            }
        };
        let mut turn = Turn::new(
            self.provider,
            self.api,
            body,
            response,
            self.sent_at,
            self.done_at,
        );
        turn.headers = self.headers;
        turn.latency_ms = Some(self.latency_ms);
        turn.first_byte_ms = self.first_byte_ms.filter(|_| self.streamed);
        turn.request_id = Some(self.request_id);
        turn
    }

    fn finish(mut self, edge: &Edge) {
        if self.too_large {
            edge.note_too_large(Some(self.request_id));
            return;
        }
        self.done_at = unix_seconds(SystemTime::now());
        self.latency_ms = self.started.elapsed().as_secs_f64() * 1000.0;
        edge.submit(Job::Call(Box::new(self)));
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

impl<S, B> Service<http::Request<Bytes>> for EdgeService<S>
where
    S: Service<http::Request<Bytes>, Response = http::Response<B>> + Send + 'static,
    S::Future: Send + 'static,
    S::Error: Send + 'static,
    B: Body<Data = Bytes> + Send + 'static,
{
    type Response = http::Response<RecordingBody<B>>;
    type Error = S::Error;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut req: http::Request<Bytes>) -> Self::Future {
        let identity = req.extensions_mut().remove::<Identity>();
        let too_large = req.body().len() > self.edge.limits().max_body_bytes;
        if too_large && api_of_path(req.uri().path()).is_some() {
            self.edge.note_too_large(None);
        }
        let call = api_of_path(req.uri().path())
            .filter(|_| !too_large)
            .map(|(provider, api)| {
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
                Call {
                    provider,
                    api,
                    request_id: random_uuid(),
                    request: req.body().clone(),
                    headers,
                    sent_at: unix_seconds(SystemTime::now()),
                    started: Instant::now(),
                    status: None,
                    streamed: false,
                    chunks: Vec::new(),
                    kept: 0,
                    ended: false,
                    broken: false,
                    too_large: false,
                    done_at: 0.0,
                    latency_ms: 0.0,
                    first_byte_ms: None,
                }
            });
        let edge = self.edge.clone();
        // The request goes upstream now: what other requests say about it is judged as of now, on the builder
        // thread, in the order the edge saw these events.
        if let Some(c) = &call {
            edge.hint(Job::SentCall(Box::new(Sent {
                provider: c.provider,
                api: c.api,
                request: c.request.clone(),
                headers: c.headers.clone(),
                sent_at: c.sent_at,
                request_id: c.request_id.clone(),
            })));
        }
        let future = self.inner.call(req);
        // Recorded even when this future is dropped before the provider answers (Unanswered's Drop).
        let mut waiting = Unanswered {
            call,
            edge: edge.clone(),
        };
        Box::pin(async move {
            let outcome = future.await;
            let call = waiting.call.take();
            match outcome {
                Ok(resp) => {
                    if let Some(c) = &call {
                        edge.hint(Job::Started(c.request_id.clone()));
                    }
                    let call = call.map(|mut c| {
                        c.status = Some(resp.status().as_u16());
                        c.streamed = resp
                            .headers()
                            .get(http::header::CONTENT_TYPE)
                            .and_then(|v| v.to_str().ok())
                            .is_some_and(|v| v.starts_with("text/event-stream"));
                        c
                    });
                    Ok(resp.map(|body| RecordingBody {
                        inner: Box::pin(body),
                        call,
                        edge,
                    }))
                }
                Err(e) => {
                    if let Some(mut c) = call {
                        c.broken = true; // (never reached the provider: the service failed)
                        c.finish(&edge);
                    }
                    Err(e)
                }
            }
        })
    }
}

/// A call whose provider has not answered yet: recorded as `client_disconnected` if it is dropped so (so the edge
/// does not count it in flight, for others with its prefix, until it is forgotten).
struct Unanswered {
    call: Option<Call>,
    edge: Arc<Edge>,
}

impl Drop for Unanswered {
    fn drop(&mut self) {
        if let Some(call) = self.call.take() {
            call.finish(&self.edge);
        }
    }
}

/// The provider's answer, passed through chunk by chunk; the call is recorded when it ends or is dropped.
pub struct RecordingBody<B> {
    inner: Pin<Box<B>>,
    call: Option<Call>,
    edge: Arc<Edge>,
}

impl<B> RecordingBody<B> {
    fn end(&mut self, ended: bool, broken: bool) {
        if let Some(mut call) = self.call.take() {
            call.ended = ended;
            call.broken = broken;
            call.finish(&self.edge);
        }
    }
}

impl<B: Body<Data = Bytes>> Body for RecordingBody<B> {
    type Data = Bytes;
    type Error = B::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, B::Error>>> {
        let this = &mut *self;
        let polled = this.inner.as_mut().poll_frame(cx);
        match &polled {
            Poll::Ready(Some(Ok(frame))) => {
                if let (Some(call), Some(data)) = (this.call.as_mut(), frame.data_ref()) {
                    if call.first_byte_ms.is_none() && !data.is_empty() {
                        call.first_byte_ms = Some(call.started.elapsed().as_secs_f64() * 1000.0);
                    }
                    if !call.too_large {
                        if call.kept + data.len() > this.edge.limits().max_body_bytes {
                            // (the answer passes through whole; the edge lets go of what it kept)
                            call.too_large = true;
                            call.chunks = Vec::new();
                            call.kept = 0;
                        } else {
                            call.kept += data.len();
                            call.chunks.push(data.clone());
                        }
                    }
                }
                if this.inner.is_end_stream() {
                    this.end(true, false);
                }
            }
            Poll::Ready(Some(Err(_))) => this.end(false, true),
            Poll::Ready(None) => this.end(true, false),
            Poll::Pending => {}
        }
        polled
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

impl<B> Drop for RecordingBody<B> {
    fn drop(&mut self) {
        // Dropped before its end: what arrived is read on the builder thread (whole, or `client_disconnected`).
        self.end(false, false);
    }
}
