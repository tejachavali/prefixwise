//! `Edge`: the edge in a gateway, a [`Recorder`] and a [`Sender`] behind one call that never waits.

use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::{NoRuntime, Recorder, Request, Sender, SenderConfig, SenderStats, Turn, TurnRecord};

/// Turns waiting to be fingerprinted. A turn holds its whole request body, so this queue is short; records, which
/// are small, wait in the sender's queue (10,000).
pub const BUILD_QUEUE: usize = 1024;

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

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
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
    jobs: Mutex<Option<SyncSender<Job>>>,
    builder: Mutex<Option<JoinHandle<()>>>,
}

impl Edge {
    /// Starts the sender on the current tokio runtime, and the builder thread.
    pub fn spawn(recorder: Recorder, config: SenderConfig) -> Result<Edge, StartError> {
        let sender = Arc::new(Sender::spawn(config)?);
        let (tx, rx) = sync_channel::<Job>(BUILD_QUEUE);
        let (r, s) = (recorder.clone(), sender.clone());
        let builder = std::thread::Builder::new()
            .name("prefixwise-edge".into())
            .spawn(move || {
                for job in rx {
                    let built =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match job {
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

    /// A job that is not a turn: when it cannot be queued, nothing is lost or counted.
    pub(crate) fn hint(&self, job: Job) -> bool {
        lock(&self.jobs)
            .clone()
            .is_some_and(|tx| tx.try_send(job).is_ok())
    }

    pub(crate) fn submit(&self, job: Job) -> bool {
        let tx = lock(&self.jobs).clone();
        let ok = tx.is_some_and(|tx| tx.try_send(job).is_ok());
        if !ok {
            self.sender
                .note_dropped("the edge's build queue is full or closed");
        }
        ok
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
