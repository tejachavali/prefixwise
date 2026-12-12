//! # prefixwise-copy
//!
//! A gateway sends Prefixwise a copy of each finished LLM call, on the side. The request path does one thing:
//! [`Copies::hand_off`] (or the [`AfterResponse`] guard, when the client's response has been written) moves the
//! call into a bounded queue with `try_send`. The call is what the gateway already holds: the request body it sent
//! and the answer it got, as shared [`Bytes`] (a clone is a reference count), its times, status and labels.
//!
//! A background thread, with a one-thread tokio runtime of its own, writes the intake's JSON around those bytes as
//! they are (this crate has no JSON parser: it cannot read a prompt) and posts up to `batch` copies at a time to a
//! `prefixwise collect` on the side (`POST /api/v1/copies`). All parsing, hashing and judging happen there, in its
//! own process. A full queue drops the copy and counts it; a post that fails is counted and never retried (the
//! intake cannot tell a retried copy from a second call, so it would be judged twice). The request never notices.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub use bytes::Bytes;
use tokio::sync::{mpsc, oneshot};

pub const COPIES_PATH: &str = "/api/v1/copies";

/// One finished call, as the gateway holds it. Nothing in it is parsed or copied here.
#[derive(Clone, Debug, Default)]
pub struct Call {
    /// `anthropic` or `openai` (the intake infers it from the body when empty).
    pub provider: &'static str,
    /// Unix seconds: when the request was sent upstream, and when its answer completed.
    pub start_time: f64,
    pub end_time: f64,
    pub status: u16,
    /// The request body exactly as sent upstream (JSON).
    pub request: Bytes,
    /// The answer as it came back, with its usage (JSON). For a streamed answer, the message the stream added up
    /// to; empty when there is none (an error status), sent as `null`.
    pub response: Bytes,
    /// Who the call belongs to, as Prefixwise's headers: `x-prefixwise-session-id`, `-agent-id`, `-task-id`,
    /// `-team`, `-org`, `-project`, and `traceparent`. Never a provider credential: the intake does not need one.
    pub labels: Vec<(&'static str, String)>,
}

impl Call {
    /// A label (see [`Call::labels`]).
    pub fn label(mut self, name: &'static str, value: impl Into<String>) -> Call {
        self.labels.push((name, value.into()));
        self
    }
}

/// Unix seconds now.
pub fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// Where and how copies are sent.
#[derive(Clone, Debug)]
pub struct Config {
    /// The intake's base URL (`http://127.0.0.1:8081`: a collector beside the gateway).
    pub url: String,
    /// The collector's `PREFIXWISE_AUTH_TOKEN`, sent as `X-Prefixwise-Token`.
    pub token: Option<String>,
    /// Copies waiting to be sent (default 1,000). Past it, copies are dropped and counted.
    pub queue: usize,
    /// Copies per post (default 100).
    pub batch: usize,
    /// A post's timeout (default 2 s).
    pub timeout: Duration,
    /// The gateway's name and version, on every row (`my-router/1.4.0`).
    pub edge: Option<String>,
    /// The gateway's own HTTP client (its roots, proxies); None: one of this crate's own (an `http://` intake only,
    /// unless the `rustls-tls` feature is on).
    pub client: Option<reqwest::Client>,
}

impl Config {
    pub fn new(url: &str) -> Config {
        Config {
            url: url.trim_end_matches('/').to_string(),
            token: None,
            queue: 1_000,
            batch: 100,
            timeout: Duration::from_secs(2),
            edge: None,
            client: None,
        }
    }
}

/// What the sender has done. Every copy handed off ends up in exactly one of `sent`, `dropped`, `failed` (or is
/// still `pending`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub handed_off: u64,
    /// Accepted by the intake (it answered 2xx; it may still drop copies of its own, counted in its `/health`).
    pub sent: u64,
    /// Not taken: the queue was full, or the sender had stopped.
    pub dropped: u64,
    /// Posted and not accepted: a transport error, a timeout, a status that is not 2xx.
    pub failed: u64,
    pub pending: u64,
}

#[derive(Default)]
struct Counts {
    handed_off: AtomicU64,
    sent: AtomicU64,
    dropped: AtomicU64,
    failed: AtomicU64,
}

struct Thread {
    stop: oneshot::Sender<()>,
    thread: JoinHandle<()>,
}

/// The queue and its sender. Cheap to clone; clones share one queue.
#[derive(Clone)]
pub struct Copies {
    tx: mpsc::Sender<Call>,
    counts: Arc<Counts>,
    thread: Arc<Mutex<Option<Thread>>>,
}

impl Copies {
    /// Starts the sender on a thread of its own (`prefixwise-copy`). Needs no tokio runtime of the gateway's.
    pub fn spawn(config: Config) -> std::io::Result<Copies> {
        let (tx, rx) = mpsc::channel::<Call>(config.queue.max(1));
        let counts = Arc::new(Counts::default());
        let (stop, stopped) = oneshot::channel();
        let c = counts.clone();
        let thread = std::thread::Builder::new()
            .name("prefixwise-copy".into())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(_) => return, // (handed-off copies then count as dropped: the queue is closed)
                };
                rt.block_on(run(config, rx, c, stopped));
            })?;
        Ok(Copies {
            tx,
            counts,
            thread: Arc::new(Mutex::new(Some(Thread { stop, thread }))),
        })
    }

    /// Hands one finished call to the sender. Never waits, never fails the caller: false (and a count) when the
    /// queue is full or the sender has stopped. No lock, no parsing, no copy of a body.
    pub fn hand_off(&self, call: Call) -> bool {
        self.counts.handed_off.fetch_add(1, Relaxed);
        if self.tx.try_send(call).is_ok() {
            return true;
        }
        self.counts.dropped.fetch_add(1, Relaxed);
        false
    }

    /// A guard that hands `call` off when it is dropped: move it into the client's response body (see the README),
    /// so the copy goes after the answer has been written, or the client left.
    pub fn after_response(&self, call: Call) -> AfterResponse {
        AfterResponse(Some((self.clone(), call)))
    }

    pub fn stats(&self) -> Stats {
        let c = &self.counts;
        let (h, s, d, f) = (
            c.handed_off.load(Relaxed),
            c.sent.load(Relaxed),
            c.dropped.load(Relaxed),
            c.failed.load(Relaxed),
        );
        Stats {
            handed_off: h,
            sent: s,
            dropped: d,
            failed: f,
            pending: h.saturating_sub(s + d + f),
        }
    }

    /// Sends what is queued (for up to `timeout`), then stops the sender's thread. Blocks the calling thread:
    /// call it at shutdown, not on a runtime worker that must keep serving. A second close does nothing.
    pub fn close(&self, timeout: Duration) {
        let Some(t) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let _ = t.stop.send(());
        let deadline = std::time::Instant::now() + timeout;
        while !t.thread.is_finished() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        if t.thread.is_finished() {
            let _ = t.thread.join();
        }
    }
}

/// Hands its call off when dropped (see [`Copies::after_response`]). Its `end_time`, if left at 0, is set then.
pub struct AfterResponse(Option<(Copies, Call)>);

impl Drop for AfterResponse {
    fn drop(&mut self) {
        if let Some((copies, mut call)) = self.0.take() {
            if call.end_time == 0.0 {
                call.end_time = now();
            }
            copies.hand_off(call);
        }
    }
}

async fn run(
    config: Config,
    mut rx: mpsc::Receiver<Call>,
    counts: Arc<Counts>,
    mut stopped: oneshot::Receiver<()>,
) {
    let client = match config.client.clone() {
        Some(c) => c,
        None => match reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .user_agent("prefixwise-copy")
            .build()
        {
            Ok(c) => c,
            Err(_) => return,
        },
    };
    let url = format!("{}{COPIES_PATH}", config.url);
    let batch_size = config.batch.max(1);
    let mut batch = Vec::with_capacity(batch_size);
    let mut stopping = false;
    loop {
        if stopping {
            // drain what is queued, then end
            while batch.len() < batch_size {
                match rx.try_recv() {
                    Ok(c) => batch.push(c),
                    Err(_) => break,
                }
            }
            if batch.is_empty() {
                return;
            }
        } else {
            tokio::select! {
                n = rx.recv_many(&mut batch, batch_size) => if n == 0 { return },
                _ = &mut stopped => { stopping = true; rx.close(); continue; }
            }
        }
        let n = batch.len() as u64;
        let body = copies_json(&batch, config.edge.as_deref());
        batch.clear();
        let mut req = client
            .post(&url)
            .timeout(config.timeout)
            .header("content-type", "application/json")
            .body(body);
        if let Some(t) = &config.token {
            req = req.header("X-Prefixwise-Token", t);
        }
        match req.send().await {
            Ok(r) if r.status().is_success() => counts.sent.fetch_add(n, Relaxed),
            _ => counts.failed.fetch_add(n, Relaxed),
        };
    }
}

/// The intake's JSON array: each copy's fields, with the bodies written in as they are (they are JSON already).
pub fn copies_json(calls: &[Call], edge: Option<&str>) -> Vec<u8> {
    let size: usize = calls
        .iter()
        .map(|c| c.request.len() + c.response.len() + 256)
        .sum();
    let mut out = Vec::with_capacity(size + 2);
    out.push(b'[');
    for (i, c) in calls.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.extend_from_slice(b"{\"provider\":");
        string(&mut out, c.provider);
        out.extend_from_slice(
            format!(
                ",\"start_time\":{},\"end_time\":{},\"status\":{}",
                number(c.start_time),
                number(c.end_time),
                c.status
            )
            .as_bytes(),
        );
        out.extend_from_slice(b",\"request_headers\":{");
        for (j, (k, v)) in c.labels.iter().enumerate() {
            if j > 0 {
                out.push(b',');
            }
            string(&mut out, k);
            out.push(b':');
            string(&mut out, v);
        }
        out.push(b'}');
        if let Some(e) = edge {
            out.extend_from_slice(b",\"edge\":");
            string(&mut out, e);
        }
        out.extend_from_slice(b",\"request\":");
        raw(&mut out, &c.request);
        out.extend_from_slice(b",\"response\":");
        raw(&mut out, &c.response);
        out.push(b'}');
    }
    out.push(b']');
    out
}

/// A body written in as it is; `null` when empty. (Not checked: a body that is not JSON makes the intake refuse
/// the whole post, counted as `failed`.)
fn raw(out: &mut Vec<u8>, body: &[u8]) {
    let trimmed = body.iter().position(|b| !b.is_ascii_whitespace());
    match trimmed {
        None => out.extend_from_slice(b"null"),
        Some(_) => out.extend_from_slice(body),
    }
}

fn number(x: f64) -> String {
    if x.is_finite() {
        format!("{x}")
    } else {
        "null".into()
    }
}

/// A JSON string.
fn string(out: &mut Vec<u8>, s: &str) {
    out.push(b'"');
    for ch in s.chars() {
        match ch {
            '"' => out.extend_from_slice(b"\\\""),
            '\\' => out.extend_from_slice(b"\\\\"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\t' => out.extend_from_slice(b"\\t"),
            c if (c as u32) < 0x20 => {
                out.extend_from_slice(format!("\\u{:04x}", c as u32).as_bytes())
            }
            c => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    out.push(b'"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_json_is_the_bodies_as_they_are_with_the_fields_around_them() {
        let call = Call {
            provider: "anthropic",
            start_time: 1.5,
            end_time: 2.25,
            status: 200,
            request: Bytes::from_static(b"{\"model\":\"m\",\"messages\":[]}"),
            response: Bytes::new(),
            labels: vec![],
        }
        .label("x-prefixwise-session-id", "a \"quoted\"\nid\u{1}");
        let out = String::from_utf8(copies_json(&[call.clone(), call], Some("r/1"))).unwrap();
        let one = "{\"provider\":\"anthropic\",\"start_time\":1.5,\"end_time\":2.25,\"status\":200,\
                   \"request_headers\":{\"x-prefixwise-session-id\":\"a \\\"quoted\\\"\\nid\\u0001\"},\
                   \"edge\":\"r/1\",\"request\":{\"model\":\"m\",\"messages\":[]},\"response\":null}";
        assert_eq!(out, format!("[{one},{one}]"));
    }
}
