//! `Edge`: the edge in a gateway, a [`Recorder`] and a [`Sender`] behind one call that never waits.
//!
//! The request path only hands off: [`Edge::record`] moves the turn (its bodies are shared `Bytes`, its headers and
//! times) into a bounded queue with `try_send`, and returns. No lock, no parsing, nothing proportional to the body.
//! A full queue drops the turn and counts it. Everything else happens on the edge's own threads, outside the
//! gateway's async runtime: the builders (fingerprinting: hashing and masking the whole prompt) and the sender (a
//! one-thread tokio runtime of its own that posts records to the collector).
//!
//! Under pressure the edge sheds its own work, never the gateway's: past a high-water mark in a builder's queue it
//! skips fingerprinting a sampled fraction of turns and records only their cheap facts (usage, timing, labels), with
//! the fraction on the record (`shed`), so the collector writes "not judged: shed under load" rather than a verdict
//! it could not make.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::edge::lock;
use crate::prefixes::Recent;
use crate::{NoRuntime, Recorder, Request, Sender, SenderConfig, SenderStats, Turn, TurnRecord};

/// Turns waiting to be fingerprinted, across all builders. A turn holds its request body (shared, not copied), so
/// this queue is short; records, which are small, wait in the sender's queue (10,000).
pub const BUILD_QUEUE: usize = 1024;

/// How long an idle builder sleeps before it looks whether the edge was closed.
const IDLE: Duration = Duration::from_millis(20);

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

/// Called on each of the edge's threads as it starts, with the thread's name (`prefixwise-edge-build-0`,
/// `prefixwise-edge-send`): the place to lower its OS priority or pin it to cores the gateway does not use (this
/// crate has no `unsafe` and no OS calls of its own; see the README).
pub type ThreadStart = Arc<dyn Fn(&str) + Send + Sync>;

/// How the edge runs beside the gateway. The defaults keep it off the gateway's runtime and threads.
#[derive(Clone)]
pub struct Options {
    pub limits: Limits,
    /// Builder threads (at least 1). Turns are spread over them by request id. Default 1.
    pub builders: usize,
    /// Turns waiting to be built, across all builders (split evenly). Default [`BUILD_QUEUE`].
    pub queue: usize,
    /// Where shedding starts, as a share of a builder's queue: past it the edge skips fingerprinting a fraction of
    /// turns that grows from 0 to 1 as the queue fills, and drops the optional [`Edge::sent`] work. 1.0 never
    /// sheds (a full queue still drops). Default 0.5.
    pub shed_from: f64,
    /// The sender runs on a one-thread tokio runtime of its own (true, the default), or on the runtime current
    /// when the edge is spawned (false: [`Edge::spawn_with`] then needs one).
    pub own_runtime: bool,
    pub on_thread_start: Option<ThreadStart>,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            limits: Limits::default(),
            builders: 1,
            queue: BUILD_QUEUE,
            shed_from: 0.5,
            own_runtime: true,
            on_thread_start: None,
        }
    }
}

impl std::fmt::Debug for Options {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Options")
            .field("limits", &self.limits)
            .field("builders", &self.builders)
            .field("queue", &self.queue)
            .field("shed_from", &self.shed_from)
            .field("own_runtime", &self.own_runtime)
            .field("on_thread_start", &self.on_thread_start.is_some())
            .finish()
    }
}

const TOO_LARGE: &str =
    "a request body or an answer over the edge's limit (Limits::max_body_bytes) was not recorded";

/// What a builder is handed: a turn, or a provider call the tower layer saw, still as bytes (it is read on the
/// builder thread, never on the request path).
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

    /// A request on its way to the provider.
    fn is_sent(&self) -> bool {
        match self {
            Job::Sent(_) => true,
            #[cfg(feature = "tower")]
            Job::SentCall(_) => true,
            _ => false,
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

    /// The request id of a turn, to let go of when the turn is dropped.
    fn into_turn_id(self) -> Option<String> {
        match self {
            Job::Turn(t) => t.request_id,
            #[cfg(feature = "tower")]
            Job::Call(c) => Some(c.into_request_id()),
            _ => None,
        }
    }

    /// The request id it belongs to, when it names one: a request's sent, started and turn go to one builder.
    fn request_id(&self) -> Option<&str> {
        match self {
            Job::Turn(t) => t.request_id.as_deref(),
            Job::Sent(r) => Some(&r.request_id),
            Job::Started(id) => Some(id),
            #[cfg(feature = "tower")]
            Job::Call(c) => Some(c.request_id()),
            #[cfg(feature = "tower")]
            Job::SentCall(s) => Some(s.request_id()),
        }
    }
}

/// Why an [`Edge`] could not start.
#[derive(Debug)]
pub enum StartError {
    /// Not inside a tokio runtime, with [`Options::own_runtime`] off.
    NoRuntime,
    /// A thread of the edge (a builder, the sender's) could not be started.
    Thread(std::io::Error),
}

impl std::fmt::Display for StartError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StartError::NoRuntime => write!(f, "{}", NoRuntime),
            StartError::Thread(e) => {
                write!(f, "a prefixwise edge thread did not start: {e}")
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

/// What the edge did with the turns it was handed, beside the sender's counts ([`Edge::stats`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkStats {
    /// Turns fingerprinted and judged.
    pub built: u64,
    /// Turns recorded with their cheap facts only, under load (`shed` on the record).
    pub shed: u64,
    /// Turns not taken: the queue was full or over its bytes, a body over the limit, or the edge closed.
    pub dropped: u64,
    /// Optional [`Edge::sent`] work skipped under load or not queued (its turn is then judged as of its end).
    pub hints_skipped: u64,
    /// Jobs waiting in the builders' queues now.
    pub waiting: u64,
}

#[derive(Default)]
struct Counts {
    built: AtomicU64,
    shed: AtomicU64,
    dropped: AtomicU64,
    hints_skipped: AtomicU64,
}

/// One builder's queue.
struct Shard {
    tx: SyncSender<(Job, usize)>,
    /// The request ids of turns dropped before the queue, for its builder to let go of (`Recorder::forget`). Bounded
    /// as the queue is: an id that does not fit is not let go of, and its request counts as in flight until it is
    /// forgotten.
    dropped: SyncSender<String>,
    /// Jobs in it now.
    depth: Arc<AtomicUsize>,
}

/// The sender's own thread and runtime, stopped at close.
struct SendThread {
    stop: tokio::sync::oneshot::Sender<()>,
    thread: JoinHandle<()>,
}

/// The edge in a gateway. [`Edge::record`] hands a turn to a builder thread, which fingerprints it and queues its
/// record for the collector. Nothing the caller does waits on either: see the module's notes.
///
/// Call [`Edge::close`] at shutdown: it records what is queued and sends it. Without it, turns and records still
/// queued when the process exits are lost, and not counted.
pub struct Edge {
    recorder: Recorder,
    sender: Arc<Sender>,
    shards: Vec<Shard>,
    closed: Arc<AtomicBool>,
    next: AtomicUsize,
    builders: Mutex<Vec<JoinHandle<()>>>,
    send_thread: Mutex<Option<SendThread>>,
    limits: Limits,
    /// The known bytes of the jobs waiting to be built.
    queued: Arc<AtomicUsize>,
    counts: Arc<Counts>,
}

impl Edge {
    /// Starts the edge with the default [`Options`]: one builder thread, and the sender on a thread and runtime of
    /// its own. Needs no tokio runtime.
    pub fn spawn(recorder: Recorder, config: SenderConfig) -> Result<Edge, StartError> {
        Edge::spawn_with(recorder, config, Options::default())
    }

    /// The same, with other [`Limits`].
    pub fn spawn_with_limits(
        recorder: Recorder,
        config: SenderConfig,
        limits: Limits,
    ) -> Result<Edge, StartError> {
        Edge::spawn_with(
            recorder,
            config,
            Options {
                limits,
                ..Options::default()
            },
        )
    }

    /// The same, with other [`Options`].
    pub fn spawn_with(
        recorder: Recorder,
        config: SenderConfig,
        options: Options,
    ) -> Result<Edge, StartError> {
        let hook = options.on_thread_start.clone();
        let (sender, send_thread) = if options.own_runtime {
            let (handle_tx, handle_rx) = std::sync::mpsc::channel();
            let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
            let hook = hook.clone();
            let thread = std::thread::Builder::new()
                .name("prefixwise-edge-send".into())
                .spawn(move || {
                    if let Some(h) = &hook {
                        h("prefixwise-edge-send");
                    }
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build();
                    let rt = match rt {
                        Ok(rt) => rt,
                        Err(e) => {
                            let _ = handle_tx.send(Err(e));
                            return;
                        }
                    };
                    let _ = handle_tx.send(Ok(rt.handle().clone()));
                    rt.block_on(async {
                        let _ = stopped.await;
                    });
                    // (dropping the runtime here ends what is left of the sender's task: close() counted it)
                })
                .map_err(StartError::Thread)?;
            let handle = match handle_rx.recv() {
                Ok(Ok(h)) => h,
                Ok(Err(e)) => return Err(StartError::Thread(e)),
                Err(_) => {
                    return Err(StartError::Thread(std::io::Error::other(
                        "the sender's thread ended before it started",
                    )))
                }
            };
            let sender = Sender::spawn_on(&handle, config);
            (Arc::new(sender), Some(SendThread { stop, thread }))
        } else {
            (Arc::new(Sender::spawn(config)?), None)
        };

        let n = options.builders.max(1);
        let per = (options.queue / n).max(1);
        let shed_from = options.shed_from.clamp(0.0, 1.0);
        let closed = Arc::new(AtomicBool::new(false));
        let queued = Arc::new(AtomicUsize::new(0));
        let counts = Arc::new(Counts::default());
        let (mut shards, mut builders) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let (tx, rx) = sync_channel::<(Job, usize)>(per);
            let (dropped_tx, dropped) = sync_channel::<String>(per);
            let depth = Arc::new(AtomicUsize::new(0));
            let builder = Builder {
                recorder: recorder.clone(),
                sender: sender.clone(),
                rx,
                dropped,
                dropped_early: Recent::default(),
                depth: depth.clone(),
                capacity: per,
                shed_from,
                closed: closed.clone(),
                queued: queued.clone(),
                counts: counts.clone(),
                max_body: options.limits.max_body_bytes,
                rng: Rng::new(i as u64),
            };
            let name = format!("prefixwise-edge-build-{i}");
            let hook = hook.clone();
            let spawned = std::thread::Builder::new()
                .name(name.clone())
                .spawn(move || {
                    if let Some(h) = &hook {
                        h(&name);
                    }
                    builder.run();
                });
            match spawned {
                Ok(t) => builders.push(t),
                Err(e) => {
                    closed.store(true, Relaxed);
                    return Err(StartError::Thread(e));
                }
            }
            shards.push(Shard {
                tx,
                dropped: dropped_tx,
                depth,
            });
        }
        Ok(Edge {
            recorder,
            sender,
            shards,
            closed,
            next: AtomicUsize::new(0),
            builders: Mutex::new(builders),
            send_thread: Mutex::new(send_thread),
            limits: options.limits,
            queued,
            counts,
        })
    }

    /// Records one turn in the background. False (and a count) when the build queue is full or the edge is closed.
    /// Never blocks, never panics, takes no lock: the turn is moved into a queue.
    pub fn record(&self, turn: Turn) -> bool {
        self.submit(Job::Turn(Box::new(turn)))
    }

    /// Optional: the request is on its way to the provider ([`Recorder::sent`]), so what other requests through this
    /// edge say about it (one with its prefix still waiting, another session's write) is judged as of now. Its
    /// [`Turn`] must carry the same `request_id`. Without it, a turn is judged as of when it completed. False when
    /// the build queue is full or the edge is closed (the turn is then judged when it completes; nothing is lost).
    /// Skipped under load.
    pub fn sent(&self, request: Request) -> bool {
        self.hint(Job::Sent(Box::new(request)))
    }

    /// Optional, after [`Edge::sent`]: the provider's answer began (its status came back), so the request no longer
    /// counts as one that requests sent after it wait on.
    pub fn started(&self, request_id: &str) -> bool {
        self.hint(Job::Started(request_id.to_string()))
    }

    /// A job that is not a turn: when it cannot be queued (or is over the limits), nothing is lost.
    pub(crate) fn hint(&self, job: Job) -> bool {
        let ok = self.enqueue(job).is_ok();
        if !ok {
            self.counts.hints_skipped.fetch_add(1, Relaxed);
        }
        ok
    }

    pub(crate) fn submit(&self, job: Job) -> bool {
        match self.enqueue(job) {
            Ok(()) => true,
            Err((why, job)) => {
                self.counts.dropped.fetch_add(1, Relaxed);
                self.sender.note_dropped(why);
                if let Some(id) = job.into_turn_id() {
                    self.let_go(id);
                }
                false
            }
        }
    }

    /// Tells the request's builder that its turn was dropped. No lock and nothing allocated: the id is moved.
    fn let_go(&self, request_id: String) {
        let shard = &self.shards[self.shard_index(&request_id)];
        let _ = shard.dropped.try_send(request_id);
    }

    /// The limits this edge was started with.
    #[cfg(feature = "tower")]
    pub(crate) fn limits(&self) -> &Limits {
        &self.limits
    }

    /// A turn not recorded because a body was over the limit (the tower layer counts its calls here), with its
    /// request id when the builder was told of its request.
    #[cfg(feature = "tower")]
    pub(crate) fn note_too_large(&self, request_id: Option<String>) {
        self.counts.dropped.fetch_add(1, Relaxed);
        self.sender.note_dropped(TOO_LARGE);
        if let Some(id) = request_id {
            self.let_go(id);
        }
    }

    fn shard_index(&self, request_id: &str) -> usize {
        fnv1a(request_id.as_bytes()) as usize % self.shards.len()
    }

    fn shard_of(&self, job: &Job) -> &Shard {
        if self.shards.len() == 1 {
            return &self.shards[0];
        }
        let i = match job.request_id() {
            Some(id) => self.shard_index(id),
            None => self.next.fetch_add(1, Relaxed) % self.shards.len(),
        };
        &self.shards[i]
    }

    /// Queues a job, or gives it back with why it was not taken.
    fn enqueue(&self, job: Job) -> Result<(), (&'static str, Job)> {
        if self.closed.load(Relaxed) {
            return Err(("the edge is closed", job));
        }
        let size = job.known_bytes();
        if job.over(self.limits.max_body_bytes) {
            return Err((TOO_LARGE, job));
        }
        let before = self.queued.fetch_add(size, Relaxed);
        if before + size > self.limits.queue_bytes {
            self.queued.fetch_sub(size, Relaxed);
            return Err((
                "the edge's build queue holds its limit of bytes (Limits::queue_bytes)",
                job,
            ));
        }
        let shard = self.shard_of(&job);
        shard.depth.fetch_add(1, Relaxed);
        match shard.tx.try_send((job, size)) {
            Ok(()) => Ok(()),
            Err(e) => {
                shard.depth.fetch_sub(1, Relaxed);
                self.queued.fetch_sub(size, Relaxed);
                Err(match e {
                    TrySendError::Full((job, _)) => ("the edge's build queue is full", job),
                    TrySendError::Disconnected((job, _)) => ("the edge's builder has stopped", job),
                })
            }
        }
    }

    /// The turn's record, built now on the calling thread (tests, or a gateway that wants it in hand).
    pub fn build(&self, turn: &Turn) -> TurnRecord {
        self.recorder.build(turn)
    }

    /// The sender's counts (records queued, sent, dropped, ...).
    pub fn stats(&self) -> SenderStats {
        self.sender.stats()
    }

    /// What the builders did: turns built, shed and dropped.
    pub fn work(&self) -> WorkStats {
        let c = &self.counts;
        WorkStats {
            built: c.built.load(Relaxed),
            shed: c.shed.load(Relaxed),
            dropped: c.dropped.load(Relaxed),
            hints_skipped: c.hints_skipped.load(Relaxed),
            waiting: self
                .shards
                .iter()
                .map(|s| s.depth.load(Relaxed) as u64)
                .sum(),
        }
    }

    /// Records what is queued and sends it (for up to `timeout` in all), then stops. A second close does nothing.
    pub async fn close(&self, timeout: Duration) {
        let start = tokio::time::Instant::now();
        self.closed.store(true, Relaxed);
        let builders: Vec<JoinHandle<()>> = std::mem::take(&mut *lock(&self.builders));
        if !builders.is_empty() {
            let joined = tokio::task::spawn_blocking(move || {
                for b in builders {
                    let _ = b.join();
                }
            });
            let _ = tokio::time::timeout(timeout, joined).await;
        }
        self.sender
            .close(timeout.saturating_sub(start.elapsed()))
            .await;
        let send_thread = lock(&self.send_thread).take();
        if let Some(t) = send_thread {
            let _ = t.stop.send(());
            let _ = tokio::task::spawn_blocking(move || t.thread.join()).await;
        }
    }
}

/// One builder thread: takes jobs from its queue until the edge is closed and the queue is empty.
struct Builder {
    recorder: Recorder,
    sender: Arc<Sender>,
    rx: Receiver<(Job, usize)>,
    /// Turns dropped before the queue (`Shard::dropped`).
    dropped: Receiver<String>,
    /// Those whose request this builder has not been told of: its `sent` was skipped, or is still in the queue (the
    /// drop overtook it), and is then not read.
    dropped_early: Recent<()>,
    depth: Arc<AtomicUsize>,
    capacity: usize,
    shed_from: f64,
    closed: Arc<AtomicBool>,
    queued: Arc<AtomicUsize>,
    counts: Arc<Counts>,
    max_body: usize,
    rng: Rng,
}

impl Builder {
    /// Lets go of the requests whose turns were dropped, so what they said of other requests does not outlast them.
    fn let_go(&mut self) {
        while let Ok(id) = self.dropped.try_recv() {
            if !self.recorder.forget(&id) {
                self.dropped_early.insert(id, ());
            }
        }
    }

    fn run(mut self) {
        loop {
            let next = self.rx.recv_timeout(IDLE);
            self.let_go(); // (before the job: a turn dropped before it was queued is let go of first)
            let (job, size) = match next {
                Ok(j) => j,
                Err(RecvTimeoutError::Timeout) if self.closed.load(Relaxed) => return,
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => return,
            };
            let request_id = job.request_id().map(String::from);
            let turn_dropped = job.is_sent()
                && request_id
                    .as_deref()
                    .is_some_and(|id| self.dropped_early.remove(id).is_some());
            // The share of turns to shed now: 0 up to the high-water mark, rising to 1 as the queue fills.
            let waiting = self.depth.load(Relaxed);
            let rate = shed_rate(waiting, self.capacity, self.shed_from);
            let shed = rate > 0.0 && self.rng.unit() < rate;
            let r = &self.recorder;
            let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match job {
                Job::Turn(turn)
                    if turn.body.len() > self.max_body
                        || turn.response.payload.len() > self.max_body =>
                {
                    self.sender.note_dropped(TOO_LARGE);
                    self.counts.dropped.fetch_add(1, Relaxed);
                    if let Some(id) = &turn.request_id {
                        r.forget(id);
                    }
                    None
                }
                Job::Turn(turn) if shed => Some((r.shed(&turn, rate), true)),
                Job::Turn(turn) => Some((r.build(&turn), false)),
                // (optional work: under load it is the first to go)
                Job::Sent(_) if rate > 0.0 || turn_dropped => {
                    self.counts.hints_skipped.fetch_add(1, Relaxed);
                    None
                }
                Job::Sent(request) => {
                    r.sent(&request);
                    None
                }
                Job::Started(request_id) => {
                    r.started(&request_id);
                    None
                }
                #[cfg(feature = "tower")]
                Job::SentCall(_) if rate > 0.0 || turn_dropped => {
                    self.counts.hints_skipped.fetch_add(1, Relaxed);
                    None
                }
                #[cfg(feature = "tower")]
                Job::SentCall(sent) => {
                    if let Some(request) = sent.into_request() {
                        r.sent(&request);
                    }
                    None
                }
                #[cfg(feature = "tower")]
                Job::Call(call) if shed => {
                    call.into_turn_unread().map(|t| (r.shed(&t, rate), true))
                }
                // (a call whose request body is not JSON is not a turn: nothing to record)
                #[cfg(feature = "tower")]
                Job::Call(call) => call.into_turn().map(|t| (r.build(&t), false)),
            }));
            self.depth.fetch_sub(1, Relaxed);
            self.queued.fetch_sub(size, Relaxed);
            match built {
                Ok(Some((record, was_shed))) => {
                    let n = if was_shed && record.shed.is_some() {
                        &self.counts.shed
                    } else {
                        &self.counts.built
                    };
                    n.fetch_add(1, Relaxed);
                    self.sender.send(&record);
                }
                Ok(None) => {}
                Err(_) => {
                    self.counts.dropped.fetch_add(1, Relaxed);
                    self.sender
                        .note_dropped("a turn could not be recorded (a bug in prefixwise-edge)");
                    if let Some(id) = &request_id {
                        self.recorder.forget(id);
                    }
                }
            }
        }
    }
}

/// The share of turns a builder sheds with `waiting` jobs queued (this one taken) of `capacity`: 0 up to
/// `shed_from` of the queue, then rising linearly to 1 when it is full. `shed_from` 1.0 never sheds.
pub(crate) fn shed_rate(waiting: usize, capacity: usize, shed_from: f64) -> f64 {
    if shed_from >= 1.0 || capacity == 0 {
        return 0.0;
    }
    let mark = shed_from * capacity as f64;
    let w = waiting as f64;
    if w <= mark {
        return 0.0;
    }
    ((w - mark) / (capacity as f64 - mark)).clamp(0.0, 1.0)
}

/// FNV-1a: a stable, cheap hash of a request id, to pick its builder.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// A small generator for the shedding sample (xorshift64*): not for anything secret.
struct Rng(u64);

impl Rng {
    fn new(salt: u64) -> Rng {
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        Rng((t ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15)) | 1)
    }

    /// A number in [0, 1).
    fn unit(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        (x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shedding_starts_at_the_mark_and_reaches_every_turn_when_full() {
        assert_eq!(shed_rate(0, 100, 0.5), 0.0);
        assert_eq!(shed_rate(50, 100, 0.5), 0.0);
        assert!((shed_rate(75, 100, 0.5) - 0.5).abs() < 1e-9);
        assert_eq!(shed_rate(100, 100, 0.5), 1.0);
        assert_eq!(shed_rate(100, 100, 1.0), 0.0); // never
        assert_eq!(shed_rate(1, 100, 0.0), 0.01);
    }

    #[test]
    fn the_sample_is_uniform_enough() {
        let mut r = Rng::new(7);
        let n = 100_000;
        let below = (0..n).filter(|_| r.unit() < 0.25).count() as f64 / n as f64;
        assert!((below - 0.25).abs() < 0.01, "{below}");
    }
}
