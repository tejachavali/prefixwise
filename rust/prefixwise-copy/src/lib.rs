//! # prefixwise-copy
//!
//! A gateway sends Prefixwise a copy of each finished LLM call, on the side. The request path does one thing:
//! [`Copies::hand_off`] (or the [`AfterResponse`] guard, when the client's response has been written) moves the
//! call into a bounded queue with `try_send`. The call is what the gateway already holds: the request body it sent
//! and the answer it got, as shared [`Bytes`] (a clone is a reference count), its times, status and labels.
//!
//! A background thread, with a one-thread tokio runtime of its own, writes each copy for the intake and posts them,
//! a batch at a time, to a `prefixwise collect` on the side (`POST /api/v1/copies`). Each body travels as a JSON
//! string, escaped on that thread: whatever the bytes hold (a client can send anything as a request body, and the
//! gateway copies it as sent) stays inside its own copy, where the intake parses it and refuses that copy alone if
//! it is not JSON. This crate has no JSON parser: it cannot read a prompt. All parsing, hashing and judging happen
//! in the collector's process.
//!
//! Bounded everywhere: a copy over `max_copy_bytes` is not taken (`too_large`); the queue holds at most `queue`
//! copies and `queue_bytes` of the gateway's bodies (`dropped` past either); a post holds at most `post_bytes`, and a
//! copy too large to post at all (`max_post_bytes`, under the intake's 32 MiB) is counted `too_large`. A post that
//! fails is counted (`failed`) and never retried (the intake would judge a retried copy twice). The request never
//! notices.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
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
    /// `-team`, `-org`, `-project`, `-tag`, and `traceparent`. Never a provider credential: the intake does not need one.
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
    /// Copies per post at most (default 100).
    pub batch: usize,
    /// A copy whose request and answer come to more than this is not taken (default 16 MiB).
    pub max_copy_bytes: usize,
    /// The bodies the queue holds at most, in all (default 256 MiB): what a hung intake can keep of the gateway's
    /// memory.
    pub queue_bytes: usize,
    /// A post's size, written (default 8 MiB): copies are cut into posts of at most this.
    pub post_bytes: usize,
    /// A copy that, written, is over this cannot be posted (the intake takes at most 32 MiB a post): counted
    /// `too_large` (default 30 MiB).
    pub max_post_bytes: usize,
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
            max_copy_bytes: 16 << 20,
            queue_bytes: 256 << 20,
            post_bytes: 8 << 20,
            max_post_bytes: 30 << 20,
            timeout: Duration::from_secs(2),
            edge: None,
            client: None,
        }
    }
}

/// What the sender has done. Every copy handed off ends up in exactly one of `sent`, `dropped`, `too_large`,
/// `failed` (or is still `pending`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub handed_off: u64,
    /// Accepted by the intake (it answered 2xx; it may still drop or refuse copies of its own, counted in its
    /// `/health`).
    pub sent: u64,
    /// Not taken: the queue was full (copies or bytes), or the sender had stopped.
    pub dropped: u64,
    /// Over `max_copy_bytes`, or too large to post (`max_post_bytes`).
    pub too_large: u64,
    /// Posted and not accepted: a transport error, a timeout, a status that is not 2xx.
    pub failed: u64,
    pub pending: u64,
    /// The bodies in the queue now.
    pub queued_bytes: u64,
}

#[derive(Default)]
struct Counts {
    handed_off: AtomicU64,
    sent: AtomicU64,
    dropped: AtomicU64,
    too_large: AtomicU64,
    failed: AtomicU64,
    queued_bytes: AtomicUsize,
}

struct Thread {
    stop: oneshot::Sender<()>,
    thread: JoinHandle<()>,
}

/// The queue and its sender. Cheap to clone; clones share one queue.
#[derive(Clone)]
pub struct Copies {
    tx: mpsc::Sender<Call>,
    max_copy_bytes: usize,
    queue_bytes: usize,
    counts: Arc<Counts>,
    thread: Arc<Mutex<Option<Thread>>>,
}

impl Copies {
    /// Starts the sender on a thread of its own (`prefixwise-copy`). Needs no tokio runtime of the gateway's.
    pub fn spawn(config: Config) -> std::io::Result<Copies> {
        let (tx, rx) = mpsc::channel::<Call>(config.queue.max(1));
        let (max_copy_bytes, queue_bytes) = (config.max_copy_bytes, config.queue_bytes);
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
            max_copy_bytes,
            queue_bytes,
            counts,
            thread: Arc::new(Mutex::new(Some(Thread { stop, thread }))),
        })
    }

    /// Hands one finished call to the sender. Never waits, never fails the caller: false (and a count) when the
    /// queue is full or the sender has stopped. No lock, no parsing, no copy of a body.
    pub fn hand_off(&self, call: Call) -> bool {
        let c = &self.counts;
        c.handed_off.fetch_add(1, Relaxed);
        let size = call.request.len() + call.response.len();
        if size > self.max_copy_bytes {
            c.too_large.fetch_add(1, Relaxed);
            return false;
        }
        if c.queued_bytes.fetch_add(size, Relaxed) + size > self.queue_bytes {
            c.queued_bytes.fetch_sub(size, Relaxed);
            c.dropped.fetch_add(1, Relaxed);
            return false;
        }
        if self.tx.try_send(call).is_ok() {
            return true;
        }
        c.queued_bytes.fetch_sub(size, Relaxed);
        c.dropped.fetch_add(1, Relaxed);
        false
    }

    /// A guard that hands `call` off when it is dropped: move it into the client's response body (see the README),
    /// so the copy goes after the answer has been written, or the client left.
    pub fn after_response(&self, call: Call) -> AfterResponse {
        AfterResponse(Some((self.clone(), call)))
    }

    pub fn stats(&self) -> Stats {
        let c = &self.counts;
        let (h, s, d, t, f) = (
            c.handed_off.load(Relaxed),
            c.sent.load(Relaxed),
            c.dropped.load(Relaxed),
            c.too_large.load(Relaxed),
            c.failed.load(Relaxed),
        );
        Stats {
            handed_off: h,
            sent: s,
            dropped: d,
            too_large: t,
            failed: f,
            pending: h.saturating_sub(s + d + t + f),
            queued_bytes: c.queued_bytes.load(Relaxed) as u64,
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
        // One post at a time: built, then sent, before the next is built. A call's bodies are let go (and leave
        // the queue's byte count) as soon as its copy is written, so the sender holds at most the queue's bytes and
        // one post.
        let mut poster = Poster::new(
            batch.drain(..).collect(),
            config.edge.as_deref(),
            config.post_bytes,
            config.max_post_bytes,
        );
        while let Some((body, n)) = poster.next_post() {
            counts
                .queued_bytes
                .fetch_sub(std::mem::take(&mut poster.freed), Relaxed);
            counts
                .too_large
                .fetch_add(std::mem::take(&mut poster.too_large), Relaxed);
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
        counts.queued_bytes.fetch_sub(poster.freed, Relaxed);
        counts.too_large.fetch_add(poster.too_large, Relaxed);
    }
}

/// One copy, as the intake reads it: its fields, and each body as a JSON string (`null` when empty). The bodies are
/// never spliced in as JSON: a client's request body may be anything, and must not be able to end its copy.
pub fn copy_json(c: &Call, edge: Option<&str>) -> Vec<u8> {
    let mut out = Vec::with_capacity(c.request.len() + c.response.len() + 256);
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
    body(&mut out, &c.request);
    out.extend_from_slice(b",\"response\":");
    body(&mut out, &c.response);
    out.push(b'}');
    out
}

/// The posts for `calls`: JSON arrays of copies, each at most `post_bytes` (a copy larger than that goes alone), and
/// how many copies were left out because, written, they are over `max_post_bytes`.
pub fn posts(
    calls: &[Call],
    edge: Option<&str>,
    post_bytes: usize,
    max_post_bytes: usize,
) -> (Vec<Vec<u8>>, u64) {
    let mut poster = Poster::new(
        calls.iter().cloned().collect(),
        edge,
        post_bytes,
        max_post_bytes,
    );
    let mut out = Vec::new();
    while let Some((body, _)) = poster.next_post() {
        out.push(body);
    }
    (out, poster.too_large)
}

/// Cuts calls into posts, one at a time, letting each call go once its copy is written.
struct Poster<'a> {
    pending: std::collections::VecDeque<Call>,
    edge: Option<&'a str>,
    post_bytes: usize,
    max_post_bytes: usize,
    /// A copy written that did not fit in the last post: the next one starts with it.
    carry: Option<Vec<u8>>,
    /// Bodies let go since this was last read (for the queue's byte count), and copies too large to post.
    freed: usize,
    too_large: u64,
}

impl<'a> Poster<'a> {
    fn new(
        pending: std::collections::VecDeque<Call>,
        edge: Option<&'a str>,
        post_bytes: usize,
        max_post_bytes: usize,
    ) -> Poster<'a> {
        Poster {
            pending,
            edge,
            post_bytes,
            max_post_bytes,
            carry: None,
            freed: 0,
            too_large: 0,
        }
    }

    /// The next post and the copies in it; None when every call is written.
    fn next_post(&mut self) -> Option<(Vec<u8>, u64)> {
        let mut post: Vec<u8> = Vec::new();
        let mut n = 0u64;
        loop {
            let one = match self.carry.take() {
                Some(one) => one,
                None => {
                    let call = self.pending.pop_front()?.taken(&mut self.freed);
                    let one = copy_json(&call, self.edge);
                    drop(call); // (the gateway's bodies, let go here)
                    if one.len() + 2 > self.max_post_bytes {
                        self.too_large += 1;
                        continue;
                    }
                    one
                }
            };
            if n > 0 && post.len() + one.len() + 2 > self.post_bytes {
                self.carry = Some(one);
                break;
            }
            post.push(if n == 0 { b'[' } else { b',' });
            post.extend_from_slice(&one);
            n += 1;
            if self.pending.is_empty() {
                break;
            }
        }
        if n == 0 {
            return None;
        }
        post.push(b']');
        Some((post, n))
    }
}

impl Call {
    /// The call, its bodies' bytes added to `freed` (they are let go when it is dropped).
    fn taken(self, freed: &mut usize) -> Call {
        *freed += self.request.len() + self.response.len();
        self
    }
}

/// A body as a JSON string; `null` when empty. Bytes that are not UTF-8 are replaced (U+FFFD): such a body is not
/// JSON either, and the intake refuses its copy.
fn body(out: &mut Vec<u8>, bytes: &[u8]) {
    if bytes.iter().all(|b| b.is_ascii_whitespace()) {
        out.extend_from_slice(b"null");
        return;
    }
    string(out, &String::from_utf8_lossy(bytes));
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
    // Runs of bytes that need no escape are copied whole (UTF-8 continuation bytes are all >= 0x80): the sender
    // writes megabytes of bodies, so this is its main cost.
    let bytes = s.as_bytes();
    out.reserve(bytes.len() + 2);
    out.push(b'"');
    let mut run = 0;
    for (i, &b) in bytes.iter().enumerate() {
        let escaped: &[u8] = match b {
            b'"' => b"\\\"",
            b'\\' => b"\\\\",
            b'\n' => b"\\n",
            b'\r' => b"\\r",
            b'\t' => b"\\t",
            0..=0x1f => b"",
            _ => continue,
        };
        out.extend_from_slice(&bytes[run..i]);
        if escaped.is_empty() {
            out.extend_from_slice(b"\\u00");
            out.push(HEX[(b >> 4) as usize]);
            out.push(HEX[(b & 0xf) as usize]);
        } else {
            out.extend_from_slice(escaped);
        }
        run = i + 1;
    }
    out.extend_from_slice(&bytes[run..]);
    out.push(b'"');
}

const HEX: &[u8; 16] = b"0123456789abcdef";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_post_is_built_only_when_the_last_one_is_out_and_its_calls_are_let_go() {
        let call = Call {
            provider: "anthropic",
            request: Bytes::from(vec![b'x'; 1 << 20]),
            ..Call::default()
        };
        let calls: std::collections::VecDeque<Call> = (0..10).map(|_| call.clone()).collect();
        let mut poster = Poster::new(calls, None, 3 << 20, 30 << 20);
        let (_, n) = poster.next_post().unwrap();
        assert_eq!(n, 2, "two 1 MiB copies fit in a 3 MiB post");
        // Only what that post needed was taken: the third copy, written, waits; the rest are not written yet.
        assert_eq!(poster.pending.len(), 7);
        assert!(poster.carry.is_some());
        assert_eq!(poster.freed, 3 << 20, "the calls written are let go");
        let mut posts = 1;
        while poster.next_post().is_some() {
            posts += 1;
        }
        assert_eq!((posts, poster.freed), (5, 10 << 20));
    }

    #[test]
    fn the_bodies_are_strings_and_the_fields_are_around_them() {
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
        let (bodies, _) = posts(&[call.clone(), call], Some("r/1"), 1 << 20, 1 << 20);
        let one = "{\"provider\":\"anthropic\",\"start_time\":1.5,\"end_time\":2.25,\"status\":200,\
                   \"request_headers\":{\"x-prefixwise-session-id\":\"a \\\"quoted\\\"\\nid\\u0001\"},\
                   \"edge\":\"r/1\",\"request\":\"{\\\"model\\\":\\\"m\\\",\\\"messages\\\":[]}\",\"response\":null}";
        assert_eq!(
            String::from_utf8(bodies[0].clone()).unwrap(),
            format!("[{one},{one}]")
        );
    }
}
