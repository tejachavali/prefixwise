//! `Edge`: the edge in a gateway, a [`Recorder`] and a [`Sender`] behind one call that never waits.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Arc, Mutex};

use crate::edge::lock;
use std::thread::JoinHandle;
use std::time::Duration;

use crate::{NoRuntime, Recorder, Request, Sender, SenderConfig, SenderStats, Turn, TurnRecord};

/// Turns waiting to be fingerprinted. A turn holds its whole request body, so this queue is short; records, which
/// are small, wait in the sender's queue (10,000).
pub const BUILD_QUEUE: usize = 1024;

/// What the edge holds at most, as the Python edge's defaults: a request body or an answer over `max_body_bytes`
/// is not recorded (the Python proxy passes a body over `PREFIXWISE_MAX_BODY_BYTES`, 32 MiB, through unexamined),
/// and turns wait to be built only while their bodies come to `queue_bytes` or less (the intake's
/// `PREFIXWISE_INTAKE_BYTES`, 256 MiB). Past either, the turn is dropped and counted, never waited for.
///
/// Bytes are counted where they are known without work on the request path: bodies handed in as bytes, and every
/// call the tower layer sees. A body handed in as a `serde_json::Value` is measured on the edge's thread, against
/// `max_body_bytes` only.
#[derive(Clone, Debug)]
pub struct Limits {
    pub max_body_bytes: usize,
    pub queue_bytes: usize,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            max_body_bytes: 32 * 1024 * 1024,
            queue_bytes: 256 * 1024 * 1024,
        }
    }
}

const TOO_LARGE: &str =
    "a request body or an answer over the edge's limit (Limits::max_body_bytes) was not recorded";

/// What the builder thread is handed: a turn, or a provider call the tower layer saw, still as bytes (it is read on
/// the builder thread, never on the request path).
pub(crate) enum Job {
    Turn(Box<Turn>),
    /// A request on its way to the provider, and the start of its answer (Recorder::sent, Recorder::started).
    Sent(Box<Request>),
    Started(String),
    #[cfg(feature = "tower")]
    Call(Box<crate::layer::Call>),
    #[cfg(feature = "tower")]
    SentCall(Box<crate::layer::Sent>),
}

impl Job {
    /// The bytes it holds that are known without work: bodies as bytes, and a call's request and answer.
    fn known_bytes(&self) -> usize {
        match self {
            Job::Turn(t) => t.body.known_len() + t.response.payload.known_len(),
            Job::Sent(r) => r.body.known_len(),
            Job::Started(_) => 0,
            #[cfg(feature = "tower")]
            Job::Call(c) => c.bytes(),
            // (its request is the same buffer as its call's)
            #[cfg(feature = "tower")]
            Job::SentCall(_) => 0,
        }
    }

    /// A body known to be over `max` (as bytes).
    fn over(&self, max: usize) -> bool {
        match self {
            Job::Turn(t) => t.body.known_len() > max || t.response.payload.known_len() > max,
            Job::Sent(r) => r.body.known_len() > max,
            _ => false,
        }
    }
}

/// Why an [`Edge`] could not start.
#[derive(Debug)]
pub enum StartError {
    /// Not inside a tokio runtime (the sender is a tokio task).
    NoRuntime,
    /// The builder thread could not be started.
    Thread(std::io::Error),
}

impl std::fmt::Display for StartError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StartError::NoRuntime => write!(f, "{}", NoRuntime),
            StartError::Thread(e) => {
                write!(f, "the prefixwise edge's builder thread did not start: {e}")
            }
        }
    }
}

impl std::error::Error for StartError {}

impl From<NoRuntime> for StartError {
    fn from(_: NoRuntime) -> StartError {
        StartError::NoRuntime
    }
}

/// The edge in a gateway. `record` hands a turn to one background thread, which fingerprints it (CPU work: hashing
/// and masking the whole prompt, kept off the async runtime) and queues its record for the collector, in the order
/// turns were recorded. Nothing the caller does waits on either.
///
/// Call [`Edge::close`] at shutdown: it records what is queued and sends it. Without it, turns and records still
/// queued when the process exits are lost, and not counted.
pub struct Edge {
    recorder: Recorder,
    sender: Arc<Sender>,
    jobs: Mutex<Option<SyncSender<(Job, usize)>>>,
    builder: Mutex<Option<JoinHandle<()>>>,
    limits: Limits,
    /// The known bytes of the jobs waiting to be built.
    queued: Arc<AtomicUsize>,
}

impl Edge {
    /// Starts the sender on the current tokio runtime, and the builder thread.
    pub fn spawn(recorder: Recorder, config: SenderConfig) -> Result<Edge, StartError> {
        Edge::spawn_with_limits(recorder, config, Limits::default())
    }

    /// The same, with other [`Limits`].
    pub fn spawn_with_limits(
        recorder: Recorder,
        config: SenderConfig,
        limits: Limits,
    ) -> Result<Edge, StartError> {
        let sender = Arc::new(Sender::spawn(config)?);
        let (tx, rx) = sync_channel::<(Job, usize)>(BUILD_QUEUE);
        let (r, s) = (recorder.clone(), sender.clone());
        let queued = Arc::new(AtomicUsize::new(0));
        let (q, max_body) = (queued.clone(), limits.max_body_bytes);
        let builder = std::thread::Builder::new()
            .name("prefixwise-edge".into())
            .spawn(move || {
                for (job, size) in rx {
                    let built =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match job {
                            Job::Turn(turn)
                                if turn.body.len() > max_body
                                    || turn.response.payload.len() > max_body =>
                            {
                                s.note_dropped(TOO_LARGE);
                                None
                            }
                            Job::Turn(turn) => Some(r.build(&turn)),
                            Job::Sent(request) => {
                                r.sent(&request);
                                None
                            }
                            Job::Started(request_id) => {
                                r.started(&request_id);
                                None
                            }
                            #[cfg(feature = "tower")]
                            Job::SentCall(sent) => {
                                if let Some(request) = sent.into_request() {
                                    r.sent(&request);
                                }
                                None
                            }
                            // (a call whose request body is not JSON is not a turn: nothing to record)
                            #[cfg(feature = "tower")]
                            Job::Call(call) => call.into_turn().map(|turn| r.build(&turn)),
                        }));
                    q.fetch_sub(size, Relaxed);
                    match built {
                        Ok(Some(record)) => {
                            s.send(&record);
                        }
                        Ok(None) => {}
                        Err(_) => s.note_dropped(
                            "a turn could not be recorded (a bug in prefixwise-edge)",
                        ),
                    }
                }
            })
            .map_err(StartError::Thread)?;
        Ok(Edge {
            recorder,
            sender,
            jobs: Mutex::new(Some(tx)),
            builder: Mutex::new(Some(builder)),
            limits,
            queued,
        })
    }

    /// Records one turn in the background. False (and a count) when the build queue is full or the edge is closed.
    /// Never blocks, never panics.
    pub fn record(&self, turn: Turn) -> bool {
        self.submit(Job::Turn(Box::new(turn)))
    }

    /// Optional: the request is on its way to the provider ([`Recorder::sent`]), so what other requests through this
    /// edge say about it (one with its prefix still waiting, another session's write) is judged as of now. Its
    /// [`Turn`] must carry the same `request_id`. Without it, a turn is judged as of when it completed. False when
    /// the build queue is full or the edge is closed (the turn is then judged when it completes; nothing is lost).
    pub fn sent(&self, request: Request) -> bool {
        self.hint(Job::Sent(Box::new(request)))
    }

    /// Optional, after [`Edge::sent`]: the provider's answer began (its status came back), so the request no longer
    /// counts as one that requests sent after it wait on.
    pub fn started(&self, request_id: &str) -> bool {
        self.hint(Job::Started(request_id.to_string()))
    }

    /// A job that is not a turn: when it cannot be queued (or is over the limits), nothing is lost or counted.
    pub(crate) fn hint(&self, job: Job) -> bool {
        self.enqueue(job).is_ok()
    }

    pub(crate) fn submit(&self, job: Job) -> bool {
        match self.enqueue(job) {
            Ok(()) => true,
            Err(why) => {
                self.sender.note_dropped(why);
                false
            }
        }
    }

    /// The limits this edge was started with.
    #[cfg(feature = "tower")]
    pub(crate) fn limits(&self) -> &Limits {
        &self.limits
    }

    /// A turn not recorded because a body was over the limit (the tower layer counts its calls here).
    #[cfg(feature = "tower")]
    pub(crate) fn note_too_large(&self) {
        self.sender.note_dropped(TOO_LARGE);
    }

    fn enqueue(&self, job: Job) -> Result<(), &'static str> {
        let size = job.known_bytes();
        if job.over(self.limits.max_body_bytes) {
            return Err(TOO_LARGE);
        }
        let before = self.queued.fetch_add(size, Relaxed);
        if before + size > self.limits.queue_bytes {
            self.queued.fetch_sub(size, Relaxed);
            return Err("the edge's build queue holds its limit of bytes (Limits::queue_bytes)");
        }
        let tx = lock(&self.jobs).clone();
        match tx.map(|tx| tx.try_send((job, size))) {
            Some(Ok(())) => Ok(()),
            _ => {
                self.queued.fetch_sub(size, Relaxed);
                Err("the edge's build queue is full or closed")
            }
        }
    }

    /// The turn's record, built now on the calling thread (tests, or a gateway that wants it in hand).
    pub fn build(&self, turn: &Turn) -> TurnRecord {
        self.recorder.build(turn)
    }

    pub fn stats(&self) -> SenderStats {
        self.sender.stats()
    }

    /// Records what is queued and sends it (for up to `timeout` in all), then stops. A second close does nothing.
    pub async fn close(&self, timeout: Duration) {
        let start = tokio::time::Instant::now();
        drop(lock(&self.jobs).take());
        let builder = lock(&self.builder).take(); // (the guard is gone before the await below)
        if let Some(b) = builder {
            let _ =
                tokio::time::timeout(timeout, tokio::task::spawn_blocking(move || b.join())).await;
        }
        self.sender
            .close(timeout.saturating_sub(start.elapsed()))
            .await;
    }
}
