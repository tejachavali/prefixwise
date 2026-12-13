//! Records over the wire (transport.Sender): one background task with a bounded queue, batches to a collector's
//! `POST /api/v1/ingest`, in the order they were queued.
//!
//! `send` never blocks and never fails the caller: it takes no lock that the task holds while it does anything
//! but count, and when the queue is full the record is dropped and counted. A collector that is down (a transport
//! error, 408, 429, 5xx) is retried with backoff (0.5, 1, 2, 4, 8 s; six attempts), then the batch is dropped and
//! counted. A batch the collector refuses (another 4xx, a redirect) is dropped and counted at once: retrying cannot
//! help. Each kind of trouble is printed to stderr once. Every record queued ends up counted once: sent, rejected
//! by the collector, or dropped (also when the sender is closed before it could send it).

use std::collections::HashSet;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use crate::json::Value;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::TurnRecord;

pub const INGEST_PATH: &str = "/api/v1/ingest";

/// How the sender batches and retries. The defaults are the Python edge's.
#[derive(Clone, Debug)]
pub struct SenderConfig {
    /// The collector's base URL (`http://collector:8081`). Use `https://` beyond one host: the token and the
    /// records travel as sent. The HTTP client honours `HTTPS_PROXY` / `HTTP_PROXY`, as the Python edge's does.
    pub url: String,
    /// `PREFIXWISE_COLLECTOR_TOKEN`, sent as `X-Prefixwise-Token`.
    pub token: Option<String>,
    pub queue_size: usize,
    pub batch_size: usize,
    pub flush: Duration,
    pub max_attempts: u32,
    pub timeout: Duration,
    /// The first wait between attempts; doubled each time, at most 8 s.
    pub backoff: Duration,
    /// The gateway's own HTTP client, with its TLS roots (a private CA, pinned roots), proxies and the rest, used as
    /// it is ([`SenderConfig::client`]). Give it one that does not follow redirects: a 3xx is then refused and
    /// counted, as this crate's own client does. None: a client of this crate's own, which reaches an `https://`
    /// collector only with the `rustls-tls` feature (see the README: this crate turns on no TLS roots by itself).
    pub client: Option<reqwest::Client>,
}

impl SenderConfig {
    pub fn new(url: &str) -> SenderConfig {
        SenderConfig {
            url: url.trim_end_matches('/').to_string(),
            token: None,
            queue_size: 10_000,
            batch_size: 200,
            flush: Duration::from_millis(250),
            max_attempts: 6,
            timeout: Duration::from_secs(10),
            backoff: Duration::from_millis(500),
            client: None,
        }
    }

    /// Sends with the gateway's own client (see [`SenderConfig::client`]).
    pub fn client(mut self, client: reqwest::Client) -> SenderConfig {
        self.client = Some(client);
        self
    }
}

/// What the sender has done so far. `retries` counts failed attempts, as the Python edge's sender does.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SenderStats {
    pub queued: u64,
    pub sent: u64,
    pub dropped: u64,
    pub rejected: u64,
    pub duplicates: u64,
    pub retries: u64,
    pub failed_batches: u64,
    /// Queued and not yet sent, refused or dropped.
    pub pending: u64,
    pub last_error: Option<String>,
}

/// `Sender::spawn` was called outside a tokio runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoRuntime;

impl std::fmt::Display for NoRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the prefixwise edge's sender must be started inside a tokio runtime")
    }
}

impl std::error::Error for NoRuntime {}

/// A lock that a panic elsewhere never makes unusable.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Default)]
struct Shared {
    queued: AtomicU64,
    sent: AtomicU64,
    dropped: AtomicU64,
    rejected: AtomicU64,
    duplicates: AtomicU64,
    retries: AtomicU64,
    failed_batches: AtomicU64,
    /// Queued records since delivered, rejected or dropped.
    settled: AtomicU64,
    /// close() was called: a batch being retried stops waiting between attempts (`wake` ends a wait under way).
    closing: AtomicBool,
    wake: tokio::sync::Notify,
    /// close() stopped waiting for the task: what was left is counted there, and the task counts nothing more.
    abandoned: AtomicBool,
    last_error: Mutex<Option<String>>,
    warned: Mutex<HashSet<String>>,
    /// The reasons for dropped records already warned about, by the address of their static text: a drop on the
    /// request path takes no lock and allocates nothing (`note_dropped`).
    drop_reasons: [AtomicUsize; DROP_REASONS],
}

/// Distinct drop reasons warned about (there are four); a fifth is counted, not warned about.
const DROP_REASONS: usize = 8;

impl Shared {
    /// One line per kind of trouble, written with no lock held and never panicking (a closed stderr).
    fn warn(&self, kind: &str, msg: &str) {
        let first = lock(&self.warned).insert(kind.to_string());
        if first {
            let _ = writeln!(std::io::stderr(), "prefixwise-edge: {msg}");
        }
    }

    fn error(&self, why: &str) {
        *lock(&self.last_error) = Some(why.to_string());
    }

    /// `n` queued records reached an end. False when close() already counted them.
    fn settle(&self, n: u64) -> bool {
        if self.abandoned.load(Relaxed) {
            return false;
        }
        self.settled.fetch_add(n, Relaxed);
        true
    }

    fn drop_batch(&self, n: usize, kind: &str, why: &str, failed: bool) {
        if !self.settle(n as u64) {
            return;
        }
        self.dropped.fetch_add(n as u64, Relaxed);
        if failed {
            self.failed_batches.fetch_add(1, Relaxed);
        }
        self.error(why);
        self.warn(kind, &format!("{n} record(s) not delivered: {why}"));
    }
}

/// Sends turn records to a collector.
pub struct Sender {
    tx: Mutex<Option<mpsc::Sender<String>>>,
    shared: Arc<Shared>,
    task: Mutex<Option<JoinHandle<()>>>,
    url: String,
}

enum Outcome {
    Delivered(Value),
    Retry(String),
    /// (the kind of refusal, its warning's key; why)
    Reject(String, String),
}

impl Sender {
    /// Starts the background task on the current tokio runtime; `Err` outside one.
    pub fn spawn(config: SenderConfig) -> Result<Sender, NoRuntime> {
        let runtime = tokio::runtime::Handle::try_current().map_err(|_| NoRuntime)?;
        Ok(Sender::spawn_on(&runtime, config))
    }

    /// Starts the background task on the given runtime (the edge's own: [`crate::Edge`]).
    pub fn spawn_on(runtime: &tokio::runtime::Handle, config: SenderConfig) -> Sender {
        let (tx, rx) = mpsc::channel(config.queue_size.max(1));
        let shared = Arc::new(Shared::default());
        let url = config.url.clone();
        let task = runtime.spawn(run(config, rx, shared.clone()));
        Sender {
            tx: Mutex::new(Some(tx)),
            shared,
            task: Mutex::new(Some(task)),
            url,
        }
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    /// Queues one record; false (and a count) when the queue is full or the sender is closed. Never blocks.
    pub fn send(&self, record: &TurnRecord) -> bool {
        self.send_wire(record.to_wire_string())
    }

    /// The same, for a record already in its wire form ([`TurnRecord::to_wire_string`]). The collector refuses a
    /// whole batch that holds anything else.
    pub fn send_wire(&self, wire: String) -> bool {
        let tx = lock(&self.tx).clone();
        let s = &self.shared;
        s.queued.fetch_add(1, Relaxed); // (before the queue: close() counts what is queued and not settled)
        let full = match tx.map(|tx| tx.try_send(wire)) {
            Some(Ok(())) => return true,
            Some(Err(mpsc::error::TrySendError::Full(_))) => true,
            _ => false,
        };
        s.queued.fetch_sub(1, Relaxed);
        s.dropped.fetch_add(1, Relaxed);
        if full {
            s.warn(
                "full",
                "the send queue is full: records are being dropped (is the collector reachable?)",
            );
        }
        false
    }

    /// A record lost before it reached the queue (the edge's build queue was full, or building it failed):
    /// counted as dropped.
    pub(crate) fn note_dropped(&self, why: &'static str) {
        self.shared.dropped.fetch_add(1, Relaxed);
        // Warned about once per reason, the first time: no lock and no allocation after that (this runs on the
        // gateway's request path when the edge is full).
        let key = why.as_ptr() as usize;
        for slot in &self.shared.drop_reasons {
            match slot.compare_exchange(0, key, Relaxed, Relaxed) {
                Ok(_) => {
                    let _ = writeln!(
                        std::io::stderr(),
                        "prefixwise-edge: records are being dropped: {why}"
                    );
                    return;
                }
                Err(seen) if seen == key => return,
                Err(_) => {}
            }
        }
    }

    pub fn stats(&self) -> SenderStats {
        let s = &self.shared;
        SenderStats {
            queued: s.queued.load(Relaxed),
            sent: s.sent.load(Relaxed),
            dropped: s.dropped.load(Relaxed),
            rejected: s.rejected.load(Relaxed),
            duplicates: s.duplicates.load(Relaxed),
            retries: s.retries.load(Relaxed),
            failed_batches: s.failed_batches.load(Relaxed),
            pending: s
                .queued
                .load(Relaxed)
                .saturating_sub(s.settled.load(Relaxed)),
            last_error: lock(&s.last_error).clone(),
        }
    }

    /// Sends what is queued (for up to `timeout`), then stops. Whatever was queued and not delivered by then (the
    /// time ran out, or the task had ended early) is counted as dropped. A second close does nothing.
    pub async fn close(&self, timeout: Duration) {
        let Some(tx) = lock(&self.tx).take() else {
            return;
        };
        self.shared.closing.store(true, Relaxed);
        self.shared.wake.notify_waiters();
        drop(tx); // the task drains the queue, then ends
        let task = lock(&self.task).take();
        if let Some(mut task) = task {
            if tokio::time::timeout(timeout, &mut task).await.is_err() {
                task.abort();
            }
        }
        let s = &self.shared;
        s.abandoned.store(true, Relaxed);
        let left = s
            .queued
            .load(Relaxed)
            .saturating_sub(s.settled.load(Relaxed));
        if left > 0 {
            s.settled.fetch_add(left, Relaxed);
            s.dropped.fetch_add(left, Relaxed);
            s.warn(
                "close",
                &format!("{left} record(s) still queued at shutdown were not delivered"),
            );
        }
    }
}

async fn run(config: SenderConfig, mut rx: mpsc::Receiver<String>, shared: Arc<Shared>) {
    let built = match config.client.clone() {
        Some(client) => Ok(client),
        None => reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none()) // a redirect would turn the POST into a GET
            .user_agent("prefixwise-edge")
            .build(),
    };
    let client = match built {
        Ok(c) => c,
        Err(e) => {
            // No client, nothing can be sent: refuse more records and count what is queued as dropped.
            rx.close();
            let mut n = 0;
            while rx.try_recv().is_ok() {
                n += 1;
            }
            shared.drop_batch(n, "client", &format!("no HTTP client ({e})"), false);
            return;
        }
    };
    let batch_size = config.batch_size.max(1);
    let mut closing = false;
    loop {
        let Some(first) = rx.recv().await else { return };
        let mut batch = vec![first];
        let deadline = tokio::time::Instant::now() + config.flush;
        while batch.len() < batch_size {
            if closing {
                match rx.try_recv() {
                    Ok(r) => batch.push(r),
                    Err(_) => break,
                }
                continue;
            }
            match tokio::time::timeout_at(deadline, rx.recv()).await {
                Ok(Some(r)) => batch.push(r),
                Ok(None) => {
                    closing = true;
                    break;
                }
                Err(_) => break,
            }
        }
        closing = closing || rx.is_closed();
        post(&client, &config, &batch, &shared, closing).await;
    }
}

async fn post(
    client: &reqwest::Client,
    config: &SenderConfig,
    batch: &[String],
    s: &Shared,
    closing: bool,
) {
    let body = format!("{{\"records\": [{}]}}", batch.join(", "));
    let url = format!("{}{INGEST_PATH}", config.url);
    let attempts = config.max_attempts.max(1);
    let mut error = String::from("no attempt made");
    let mut made = 0;
    for attempt in 0..attempts {
        made = attempt + 1;
        let mut req = client
            .post(&url)
            .timeout(config.timeout)
            .header("Content-Type", "application/json")
            .body(body.clone());
        if let Some(t) = &config.token {
            req = req.header("X-Prefixwise-Token", t);
        }
        let outcome = match req.send().await {
            Err(e) => Outcome::Retry(format!("{e}")),
            Ok(r) => {
                let status = r.status().as_u16();
                if (200..300).contains(&status) {
                    // A reply cut short is retried (the collector skips records it already has: duplicates).
                    match r.text().await {
                        Ok(text) => {
                            Outcome::Delivered(crate::json::from_str(&text).unwrap_or(Value::Null))
                        }
                        Err(e) => Outcome::Retry(format!("{e}")),
                    }
                } else if (300..400).contains(&status) {
                    let to = r
                        .headers()
                        .get("location")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    Outcome::Reject(
                        format!("redirect:{status}"),
                        format!("HTTP {status} redirect from {url} to {to}: point the edge at the final URL"),
                    )
                } else if matches!(status, 408 | 429 | 500 | 502 | 503 | 504) {
                    Outcome::Retry(format!("HTTP {status}"))
                } else {
                    Outcome::Reject(
                        format!("refused:{status}"),
                        format!("HTTP {status} from {url}"),
                    )
                }
            }
        };
        match outcome {
            Outcome::Delivered(reply) => {
                let n = batch.len() as u64;
                if !s.settle(n) {
                    return; // counted as dropped at close; delivered after all, but not counted twice
                }
                let rejected = reply
                    .get("rejected")
                    .and_then(Value::as_array)
                    .map_or(0, |r| r.len());
                let rejected = (rejected as u64).min(n);
                s.sent.fetch_add(n - rejected, Relaxed);
                s.rejected.fetch_add(rejected, Relaxed);
                let duplicates = crate::py::int_of(reply.get("duplicates"))
                    .unwrap_or(0)
                    .max(0) as u64;
                s.duplicates.fetch_add(duplicates, Relaxed);
                if rejected > 0 {
                    let first = reply["rejected"][0]
                        .get("error")
                        .cloned()
                        .unwrap_or_else(|| reply["rejected"][0].clone());
                    s.warn(
                        "rejected",
                        &format!("the collector rejected {rejected} record(s): {first}"),
                    );
                }
                return;
            }
            Outcome::Reject(kind, why) => {
                s.drop_batch(batch.len(), &kind, &why, false);
                return;
            }
            Outcome::Retry(why) => {
                s.retries.fetch_add(1, Relaxed);
                s.error(&why);
                error = why;
            }
        }
        if attempt + 1 < attempts {
            if closing || s.closing.load(Relaxed) {
                break; // shutting down: no backoff on the drain budget
            }
            let wait = config
                .backoff
                .saturating_mul(1 << attempt.min(16))
                .min(Duration::from_secs(8));
            let woken = s.wake.notified();
            tokio::pin!(woken);
            woken.as_mut().enable(); // (registered before the flag is read: a close in between still wakes it)
            if !s.closing.load(Relaxed) {
                tokio::select! {
                    _ = tokio::time::sleep(wait) => {}
                    _ = woken => {}
                }
            }
        }
    }
    let why = format!("gave up after {made} attempt(s) ({error})");
    s.drop_batch(batch.len(), "gave-up", &why, true);
}
