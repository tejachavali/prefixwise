//! Records over the wire (transport.Sender): one background task with a bounded queue, batches to a collector's
//! `POST /api/v1/ingest`, in the order they were queued.
//!
//! `send` never blocks and never fails the caller: when the queue is full the record is dropped and counted. A
//! collector that is down (a transport error, 408, 429, 5xx) is retried with backoff (0.5, 1, 2, 4, 8 s; six
//! attempts), then the batch is dropped and counted. A batch the collector refuses (400, 401, 413, a redirect) is
//! dropped and counted at once: retrying cannot help. Each kind of trouble is printed to stderr once.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::Value;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

pub const INGEST_PATH: &str = "/api/v1/ingest";

/// How the sender batches and retries. The defaults are the Python edge's.
#[derive(Clone, Debug)]
pub struct SenderConfig {
    /// The collector's base URL (`http://collector:8081`).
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
        }
    }
}

/// What the sender has done so far.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SenderStats {
    pub queued: u64,
    pub sent: u64,
    pub dropped: u64,
    pub rejected: u64,
    pub duplicates: u64,
    pub retries: u64,
    pub failed_batches: u64,
    pub last_error: Option<String>,
}

#[derive(Default)]
struct Shared {
    stats: SenderStats,
    /// Queued records that have been delivered, refused or dropped since.
    settled: u64,
    warned: HashSet<String>,
}

impl Shared {
    fn warn(&mut self, kind: &str, msg: &str) {
        if self.warned.insert(kind.to_string()) {
            eprintln!("prefixwise-edge: {msg}");
        }
    }
}

/// Sends wire records (JSON text, as [`crate::TurnRecord::to_wire_string`] writes it) to a collector.
pub struct Sender {
    tx: Mutex<Option<mpsc::Sender<String>>>,
    shared: Arc<Mutex<Shared>>,
    task: Mutex<Option<JoinHandle<()>>>,
    url: String,
}

enum Outcome {
    Delivered(Value),
    Retry(String),
    Reject(String),
}

impl Sender {
    /// Starts the background task on the current tokio runtime (call it from inside one).
    pub fn spawn(config: SenderConfig) -> Sender {
        let (tx, rx) = mpsc::channel(config.queue_size.max(1));
        let shared = Arc::new(Mutex::new(Shared::default()));
        let url = config.url.clone();
        let task = tokio::spawn(run(config, rx, shared.clone()));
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
    pub fn send(&self, record: String) -> bool {
        let tx = self.tx.lock().ok().and_then(|t| t.clone());
        let result = match tx {
            Some(tx) => tx
                .try_send(record)
                .map_err(|e| matches!(e, mpsc::error::TrySendError::Full(_))),
            None => Err(false),
        };
        let mut s = self.shared.lock().expect("sender state");
        match result {
            Ok(()) => {
                s.stats.queued += 1;
                true
            }
            Err(full) => {
                s.stats.dropped += 1;
                if full {
                    s.warn("full", "the send queue is full: records are being dropped (is the collector reachable?)");
                }
                false
            }
        }
    }

    pub fn stats(&self) -> SenderStats {
        self.shared.lock().expect("sender state").stats.clone()
    }

    /// Sends what is queued (for up to `timeout`), then stops. What could not be sent in time is counted as
    /// dropped. A second close does nothing.
    pub async fn close(&self, timeout: Duration) {
        let tx = self.tx.lock().ok().and_then(|mut t| t.take());
        let Some(tx) = tx else { return };
        drop(tx); // the task drains the queue, then ends
        let task = self.task.lock().ok().and_then(|mut t| t.take());
        if let Some(mut task) = task {
            if tokio::time::timeout(timeout, &mut task).await.is_err() {
                task.abort();
                let mut s = self.shared.lock().expect("sender state");
                let left = s.stats.queued.saturating_sub(s.settled);
                s.settled += left;
                s.stats.dropped += left;
                if left > 0 {
                    s.warn(
                        "close",
                        &format!("{left} record(s) still queued at shutdown were not delivered"),
                    );
                }
            }
        }
    }
}

async fn run(config: SenderConfig, mut rx: mpsc::Receiver<String>, shared: Arc<Mutex<Shared>>) {
    let client = match reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none()) // a redirect would turn the POST into a GET
        .timeout(config.timeout)
        .user_agent("prefixwise-edge")
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            shared
                .lock()
                .expect("sender state")
                .warn("client", &format!("no HTTP client ({e}): nothing is sent"));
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
        if rx.is_closed() {
            closing = true;
        }
        post(&client, &config, &batch, &shared, closing || rx.is_closed()).await;
    }
}

async fn post(
    client: &reqwest::Client,
    config: &SenderConfig,
    batch: &[String],
    shared: &Mutex<Shared>,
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
                    let text = r.text().await.unwrap_or_default();
                    Outcome::Delivered(serde_json::from_str(&text).unwrap_or(Value::Null))
                } else if (300..400).contains(&status) {
                    let to = r
                        .headers()
                        .get("location")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    Outcome::Reject(format!("HTTP {status} redirect from {url} to {to}: point the edge at the final URL"))
                } else if matches!(status, 408 | 429 | 500 | 502 | 503 | 504) {
                    Outcome::Retry(format!("HTTP {status}"))
                } else {
                    Outcome::Reject(format!("HTTP {status} from {url}"))
                }
            }
        };
        match outcome {
            Outcome::Delivered(reply) => {
                let rejected = reply
                    .get("rejected")
                    .and_then(Value::as_array)
                    .map_or(0, |r| r.len()) as u64;
                let duplicates = reply.get("duplicates").and_then(Value::as_u64).unwrap_or(0);
                let mut s = shared.lock().expect("sender state");
                s.settled += batch.len() as u64;
                s.stats.sent += batch.len() as u64 - rejected.min(batch.len() as u64);
                s.stats.rejected += rejected;
                s.stats.duplicates += duplicates;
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
            Outcome::Reject(why) => {
                drop_batch(shared, batch.len(), &why, false);
                return;
            }
            Outcome::Retry(why) => {
                error = why;
                let mut s = shared.lock().expect("sender state");
                s.stats.retries += 1;
                s.stats.last_error = Some(error.clone());
            }
        }
        if attempt + 1 < attempts {
            if closing {
                break; // shutting down: no backoff on the drain budget
            }
            let wait = config
                .backoff
                .saturating_mul(1 << attempt.min(16))
                .min(Duration::from_secs(8));
            tokio::time::sleep(wait).await;
        }
    }
    drop_batch(
        shared,
        batch.len(),
        &format!("gave up after {made} attempt(s) ({error})"),
        true,
    );
}

fn drop_batch(shared: &Mutex<Shared>, n: usize, why: &str, failed: bool) {
    let mut s = shared.lock().expect("sender state");
    s.settled += n as u64;
    s.stats.dropped += n as u64;
    s.stats.last_error = Some(why.to_string());
    if failed {
        s.stats.failed_batches += 1;
    }
    let kind = format!("drop:{}", why.split(' ').next().unwrap_or(""));
    s.warn(&kind, &format!("{n} record(s) not delivered: {why}"));
}
