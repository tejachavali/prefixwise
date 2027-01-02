//! The edge: from what a gateway sent and got back, the turn record (proxy.PrefixwiseProxy.prepare, finalize,
//! record_failure and _record, minus what this edge does not port; see the README).

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::json::{Body, Map, Value};
use sha2::{Digest, Sha256};

use crate::blocks::{extract_blocks, Api, Provider};
use crate::facts::{body_facts, cache_writes, normalize_usage, usage_facts, Facts};
use crate::fingerprint::BlockFingerprint;
use crate::fingerprint::{cache_markers, hex, Fingerprinter, SegmentSalt};
use crate::prefixes::{Prefixes, Recent};
use crate::py::{self, dget, or_empty, PyResult};
use crate::record::{owner_label, params, TurnRecord};

/// The edge's name and version on its records unless the gateway names its own.
pub const DEFAULT_EDGE: &str = concat!("prefixwise-edge-rs/", env!("CARGO_PKG_VERSION"));
const MAX_ID_CHARS: usize = 256;
/// OpenHands SDK 1.66.0 and later, with OH_LLM_GATEWAY_ATTRIBUTION naming the gateway's base URL: the root
/// conversation's id, which its subagents share (proxy.OPENHANDS_ROOT).
const OPENHANDS_ROOT: &str = "x-openhands-root-session-id";
const PREFIXWISE_FIELDS: [&str; 5] = [
    "session_id",
    "agent_id",
    "task_id",
    "prefixwise_compaction_event",
    "prefixwise_upstream_session_id",
];
const USAGE_COUNTS: [&str; 5] = [
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "cache_creation",
];

/// The provider's answer: its HTTP status and its JSON body. For a stream, [`crate::StreamReader`] makes one (the
/// id, model, usage and diagnostics the stream carried).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Response {
    pub status: u16,
    pub payload: Body,
    /// Set when the answer did not arrive whole (`upstream_dropped`, `client_disconnected`, a stream's error
    /// event): the turn is recorded as a failure under this name, with no usage.
    pub error: Option<String>,
}

impl Response {
    /// `payload`: the answer's JSON: the bytes received, the gateway's own `serde_json::Value`, or this crate's
    /// [`Value`]. Read when the record is built, never here.
    pub fn new(status: u16, payload: impl Into<Body>) -> Response {
        Response {
            status,
            payload: payload.into(),
            error: None,
        }
    }

    /// An answer that failed for a reason the payload does not carry (a stream cut short, a client that left).
    /// `error` is a label (`upstream_dropped`, `client_disconnected`, an error event's type), never a message: one
    /// that is not a plain label is recorded as `upstream_error`, so no text can ride in it.
    pub fn failed(status: u16, error: &str) -> Response {
        Response {
            status,
            payload: Body::default(),
            error: Some(error.to_string()),
        }
    }
}

/// One turn as the gateway saw it on its way to the provider.
#[derive(Clone, Debug)]
pub struct Turn {
    pub provider: Provider,
    pub api: Api,
    /// The request body exactly as sent to the provider (after the gateway translated it): the bytes sent, the
    /// gateway's own `serde_json::Value`, or this crate's [`Value`]. Read when the record is built, on the edge's
    /// thread.
    pub body: Body,
    /// Request headers, any case. Identity comes from Prefixwise's own headers (`x-prefixwise-session-id`,
    /// `-agent-id`, `-task-id`, `-team`, `-org`, `-project`, `-tag`, `-fork-of`, `-compaction-event`, `-cache-ttl`),
    /// a client's (`x-session-id`, Codex's `thread-id`/`session-id`, `x-claude-code-session-id`, OpenHands'
    /// `x-openhands-root-session-id`, also the task), and the
    /// credential's workspace from `x-api-key`, `api-key` or `authorization` (only a 12-hex digest is kept).
    pub headers: Vec<(String, String)>,
    pub response: Response,
    /// Unix seconds when the request was sent, and when its response completed.
    pub sent_at: f64,
    pub done_at: f64,
    /// Time spent waiting on the provider, and the gateway's own time, in milliseconds, when it measures them.
    pub latency_ms: Option<f64>,
    pub overhead_ms: Option<f64>,
    /// A streamed answer: milliseconds from the send to the answer's first bytes, when the gateway measures them
    /// ([`crate::EdgeLayer`] does). Recorded only when the request asked for a stream.
    pub first_byte_ms: Option<f64>,
    /// The gateway's request id for this turn; a random UUID when None.
    pub request_id: Option<String>,
}

impl Turn {
    pub fn new(
        provider: Provider,
        api: Api,
        body: impl Into<Body>,
        response: Response,
        sent_at: f64,
        done_at: f64,
    ) -> Turn {
        Turn {
            provider,
            api,
            body: body.into(),
            headers: Vec::new(),
            response,
            sent_at,
            done_at,
            latency_ms: None,
            overhead_ms: None,
            first_byte_ms: None,
            request_id: None,
        }
    }

    /// Adds a header (the way to name the session, agent, task or owner when the gateway knows them).
    pub fn header(mut self, name: &str, value: &str) -> Turn {
        self.headers
            .push((name.to_ascii_lowercase(), value.to_string()));
        self
    }
}

/// Unix seconds of a `SystemTime`.
pub fn unix_seconds(t: std::time::SystemTime) -> f64 {
    t.duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// A request as it goes to the provider (for [`Recorder::sent`]): the turn's request, before its answer.
#[derive(Clone, Debug)]
pub struct Request {
    pub provider: Provider,
    pub api: Api,
    /// As [`Turn::body`].
    pub body: Body,
    pub headers: Vec<(String, String)>,
    /// Unix seconds when it was sent.
    pub sent_at: f64,
    /// The id its [`Turn`] will carry.
    pub request_id: String,
}

impl Request {
    pub fn new(
        provider: Provider,
        api: Api,
        body: impl Into<Body>,
        sent_at: f64,
        request_id: &str,
    ) -> Request {
        Request {
            provider,
            api,
            body: body.into(),
            headers: Vec::new(),
            sent_at,
            request_id: request_id.to_string(),
        }
    }

    /// Adds a header, as [`Turn::header`].
    pub fn header(mut self, name: &str, value: &str) -> Request {
        self.headers
            .push((name.to_ascii_lowercase(), value.to_string()));
        self
    }
}

/// What the edge reads from a request before it is answered (Recorder::prepare).
#[derive(Debug)]
struct Prepared {
    given: Option<String>,
    session_id: String,
    session_is_user: bool,
    task_id: Option<String>,
    agent_id: String,
    /// The client's own compaction flag (the summaries it carries are judged at the build: Recorder::compacted).
    flagged: bool,
    forward: Value,
    thread: Option<String>,
    judge_body: Option<Value>,
    credential: String,
    facts_model: String,
    ctx_model: String,
    fork_of: Option<String>,
    cache_ttl: Option<String>,
    team: Option<String>,
    org: Option<String>,
    project: Option<String>,
    tag: Option<String>,
}

/// The request bodies [`Recorder::sent`] read, kept for its turn's build so the body is not read twice, up to
/// this many bytes in all (as sent); past it a turn's body is read again when it is built.
const PARSED_BYTES: usize = 64 * 1024 * 1024;

/// A request sent and not yet built: its facts, and what was read from its body when it was sent.
#[derive(Debug)]
struct Pending {
    facts: Facts,
    parsed: Option<Box<Parsed>>,
}

#[derive(Debug)]
struct Parsed {
    body: Value,
    prepared: Prepared,
    /// The body's bytes as sent (counted against PARSED_BYTES).
    bytes: usize,
}

/// A compaction summary seen (`PrefixwiseProxy._summaries_seen`): a request that carries it was answered, or not yet,
/// and these requests in flight carry it, with when each was sent.
#[derive(Clone, Debug)]
enum Summary {
    /// When a request that carries it was first answered (its turn's end).
    Answered(f64),
    Flying(Vec<(String, f64)>),
}

/// `proxy.UPSTREAM_TIMEOUT`: a request that carries a compaction summary and is not settled this long after it was
/// sent is no longer in flight, and taken as answered.
const UPSTREAM_TIMEOUT: f64 = 600.0;

/// What the edge remembers across turns: its prefixes (crate::prefixes), and the requests sent and not yet built
/// (at most MAX_PREFIXES; a turn whose entry went is judged as sent when it completed).
#[derive(Debug, Default)]
struct State {
    prefixes: Prefixes,
    /// Compaction summaries seen (`session\x1fmodel\x1fdigest`): answered, or the requests in flight that carry
    /// them as their conversation's compaction (`Recorder::compacted`).
    summaries: Recent<Summary>,
    /// The summary keys each request carries as a compaction: seen once it is answered, let go if it fails upstream
    /// (`Recorder::settle_summaries`).
    summaries_first: Recent<Vec<String>>,
    pending: Recent<Pending>,
    /// The bytes of the bodies kept in `pending`.
    parsed_bytes: usize,
}

impl State {
    fn take_pending(&mut self, request_id: &str) -> Option<Pending> {
        let p = self.pending.remove(request_id)?;
        if let Some(x) = &p.parsed {
            self.parsed_bytes -= x.bytes;
        }
        Some(p)
    }

    fn put_pending(&mut self, request_id: String, pending: Pending) {
        if let Some(x) = &pending.parsed {
            self.parsed_bytes += x.bytes;
        }
        for gone in self.pending.push(request_id, pending) {
            if let Some(x) = gone.parsed {
                self.parsed_bytes -= x.bytes;
            }
        }
    }
}

/// What Claude Code puts at the start of the user message that holds its compaction summary (proxy.CLAUDE_CODE_SUMMARY,
/// which says which builds it was read from and when).
const CLAUDE_CODE_SUMMARY: &str =
    "This session is being continued from a previous conversation that ran out of context.";
/// Codex CLI's, followed by a line break (proxy.CODEX_SUMMARY: read at Codex rust-v0.178.0 on 2026-12-17).
const CODEX_SUMMARY: &str = "Another language model started to solve this problem and produced a summary of its \
     thinking process. You also have access to the state of the tools that were used by that language model. Use \
     this to build on the work that has already been done and avoid duplicating work. Here is the summary produced \
     by the other language model, use the information in this summary to assist with your own analysis:\n";

/// A message's text: its string content, or its text blocks (`text`, `input_text`) joined by line breaks.
fn message_text(message: &Value) -> String {
    match py::get(message, "content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .filter(|b| {
                matches!(
                    py::get(b, "type").and_then(Value::as_str),
                    Some("text" | "input_text")
                )
            })
            .filter_map(|b| py::get(b, "text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// `proxy.compaction_summaries`: digests of the compaction summaries a request carries (Claude Code's, Codex's), in
/// `messages` or a Responses `input`, or a Responses `compaction` item's encrypted summary.
pub fn compaction_summaries(body: &Value) -> Vec<String> {
    let mut found = Vec::new();
    for key in ["messages", "input"] {
        let Some(items) = py::get(body, key).and_then(Value::as_array) else {
            continue;
        };
        for item in items {
            if !matches!(item, Value::Object(_)) {
                continue;
            }
            let kind = py::get(item, "type").and_then(Value::as_str);
            let encrypted = py::get(item, "encrypted_content").and_then(Value::as_str);
            if let (Some("compaction" | "compaction_summary"), Some(e)) = (kind, encrypted) {
                found.push(e.to_string());
            } else if py::get(item, "role").and_then(Value::as_str) == Some("user") {
                let text = message_text(item);
                let text = text.trim_start();
                if text.starts_with(CLAUDE_CODE_SUMMARY) || text.starts_with(CODEX_SUMMARY) {
                    found.push(text.to_string());
                }
            }
        }
    }
    found
        .iter()
        .map(|t| hex(&Sha256::digest(t.as_bytes())))
        .collect()
}

pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Builds turn records, and keeps what one turn's record says about the others (requests with the same prefix in
/// flight, other sessions' writes). Cheap to clone, and clones share that state: share one per gateway process.
#[derive(Clone, Debug)]
pub struct Recorder {
    fingerprinter: Fingerprinter,
    edge: String,
    state: Arc<Mutex<State>>,
}

impl Recorder {
    /// `hmac_key`: the per-install key (the collector's fleet shares it), None for plain SHA-256. `edge`: this
    /// gateway's name and version (`nasiko-llm-router/0.3.1`), recorded on every row.
    pub fn new(hmac_key: Option<&[u8]>, edge: &str) -> Recorder {
        Recorder::with_salt(hmac_key, edge, SegmentSalt::random())
    }

    /// The same, with a given segment salt (tests and conformance fixtures only: a fixed salt makes segment digests
    /// of short lines guessable across processes).
    pub fn with_salt(hmac_key: Option<&[u8]>, edge: &str, salt: SegmentSalt) -> Recorder {
        Recorder {
            fingerprinter: Fingerprinter::new(hmac_key, salt),
            edge: edge.to_string(),
            state: Arc::default(),
        }
    }

    /// What the edge reads from a request before it is answered (prepare): its identity, the body the provider
    /// received and the body judged. Its facts are [`Recorder::facts_of`].
    fn prepare(
        &self,
        provider: Provider,
        body: &Value,
        headers: &[(String, String)],
        request_id: &str,
        at: f64,
    ) -> Prepared {
        let headers: Vec<(String, String)> = headers
            .iter()
            .map(|(k, v)| (k.to_ascii_lowercase(), v.clone()))
            .collect();
        let header = |name: &str| {
            headers
                .iter()
                .rev()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.as_str())
        };
        let id_header = |name: &str| header(name).filter(|v| v.chars().count() <= MAX_ID_CHARS);
        let truthy_header = |name: &str| id_header(name).filter(|v| !v.is_empty());

        // -- identity (prepare) --
        let client_key =
            header("x-session-id").filter(|v| !v.is_empty() && v.chars().count() <= MAX_ID_CHARS);
        let metadata_user = match py::get(body, "metadata") {
            Some(m @ Value::Object(_)) => py::get(m, "user_id"),
            _ => None,
        };
        let cc_session = claude_code_session(metadata_user);
        let openhands_root = short_id(
            header(OPENHANDS_ROOT)
                .map(|v| Value::String(v.into()))
                .as_ref(),
        );
        let given: Option<String> = truthy_header("x-prefixwise-session-id")
            .map(String::from)
            .or_else(|| {
                py::get(body, "session_id")
                    .filter(|v| py::truthy(v))
                    .map(py::str_of)
            })
            .or_else(|| {
                header("thread-id")
                    .filter(|v| !v.is_empty())
                    .map(String::from)
            })
            .or_else(|| {
                header("session-id")
                    .filter(|v| !v.is_empty())
                    .map(String::from)
            })
            .or_else(|| {
                short_id(
                    header("x-claude-code-session-id")
                        .map(|v| Value::String(v.into()))
                        .as_ref(),
                )
            })
            .or_else(|| cc_session.clone())
            .or_else(|| openhands_root.clone()) // OpenHands: the root conversation (#264)
            .or_else(|| client_key.map(String::from));
        let user_id = if cc_session.is_some() {
            None
        } else {
            short_id(metadata_user)
        }
        .or_else(|| short_id(py::get(body, "user")));
        let session_is_user = given.is_none() && user_id.is_some();
        let session_id = given
            .clone()
            .or(user_id)
            .unwrap_or_else(|| "default".into());
        // OpenHands' root conversation is shared by its subagents: one task, whose cost is theirs together (#264).
        let task_id = truthy_header("x-prefixwise-task-id")
            .map(String::from)
            .or_else(|| {
                py::get(body, "task_id")
                    .filter(|v| py::truthy(v))
                    .map(py::str_of)
            })
            .or(openhands_root);
        let agent_id = truthy_header("x-prefixwise-agent-id")
            .map(String::from)
            .or_else(|| {
                py::get(body, "agent_id")
                    .filter(|v| py::truthy(v))
                    .map(py::str_of)
            })
            .unwrap_or_else(|| "proxy".into());
        let flagged = py::opt_truthy(py::get(body, "prefixwise_compaction_event"))
            || matches!(header("x-prefixwise-compaction-event"), Some("1" | "true"));
        // (always: it remembers the summaries this request carries, for the requests after it)
        self.compacted(&session_id, body, request_id, at, at);

        // What the provider received: Prefixwise's own fields are never sent (the Python edge strips them).
        let mut forward = body.clone();
        if let Some(o) = forward.as_object_mut() {
            for f in PREFIXWISE_FIELDS {
                o.shift_remove(f);
            }
        }
        // An Anthropic message thread: judged without its `thread` field. A continue request carries only its new
        // messages, and this edge keeps no thread store, so its thread's start is always unseen here.
        let thread = match (provider, py::get(body, "thread")) {
            (Provider::Anthropic, Some(t @ Value::Object(_))) => py::get(t, "type")
                .and_then(Value::as_str)
                .filter(|k| matches!(*k, "create" | "continue"))
                .map(String::from),
            _ => None,
        };
        let judge_body = thread.as_ref().map(|_| {
            let mut b = forward.clone();
            if let Some(o) = b.as_object_mut() {
                o.shift_remove("thread");
            }
            b
        });

        let nonempty = |name: &str| header(name).filter(|v| !v.is_empty());
        let given_key = nonempty("x-api-key")
            .or_else(|| nonempty("api-key"))
            .or_else(|| nonempty("authorization"));
        let credential = hex(&Sha256::digest(given_key.unwrap_or("").as_bytes()))[..12].to_string();
        let facts_model = match body.as_object().and_then(|o| o.get("model")) {
            None => String::new(),
            Some(m) => py::str_of(m),
        };
        let ctx_model = body
            .as_object()
            .and_then(|o| o.get("model"))
            .map(py::str_of)
            .unwrap_or_else(|| "unknown".into());
        Prepared {
            given,
            session_id,
            session_is_user,
            task_id,
            agent_id,
            flagged,
            forward,
            thread,
            judge_body,
            credential,
            facts_model,
            ctx_model,
            fork_of: header("x-prefixwise-fork-of").map(String::from),
            cache_ttl: header("x-prefixwise-cache-ttl").map(String::from),
            team: owner_label(header("x-prefixwise-team")),
            org: owner_label(header("x-prefixwise-org")),
            project: owner_label(header("x-prefixwise-project")),
            tag: owner_label(header("x-prefixwise-tag")),
        }
    }

    /// The request's facts (body_facts), before its answer.
    fn facts_of(&self, provider: Provider, p: &Prepared) -> Facts {
        let judged = p.judge_body.as_ref().unwrap_or(&p.forward);
        body_facts(
            provider,
            judged,
            &p.facts_model,
            &p.credential,
            self.fingerprinter.key(),
            p.thread.is_some(),
        )
    }

    /// `PrefixwiseProxy._compacted`: whether this request is its conversation's compaction, read from the request
    /// (#235): it carries a compaction summary that no answered request in this session and model has carried. Until
    /// one is answered, each request that carries it is the compaction (a client's retry sent while the first is
    /// still in flight). Read at the send (`sent`) to remember the summaries, and again at the build, which decides:
    /// sent before a request that carries it was answered (`at`: now; `sent_at`: this request's send), it is the
    /// compaction; sent after, it is not, though it was read at its send while the compaction turn was not yet built.
    /// A carrier not settled within UPSTREAM_TIMEOUT of its send is taken as answered then.
    fn compacted(
        &self,
        session_id: &str,
        body: &Value,
        request_id: &str,
        at: f64,
        sent_at: f64,
    ) -> bool {
        let digests = compaction_summaries(body);
        if digests.is_empty() {
            return false;
        }
        let model = py::get(body, "model")
            .map(py::str_of)
            .unwrap_or_else(|| "unknown".into());
        let mut state = lock(&self.state);
        let mut first = false;
        let mut mine = state.summaries_first.remove(request_id).unwrap_or_default();
        for d in digests {
            let key = format!("{session_id}\x1f{model}\x1f{d}");
            let summary = match state.summaries.get(&key) {
                None => Summary::Flying(Vec::new()),
                // Answered after this request was sent: it was in flight then, so this is the compaction too.
                Some(Summary::Answered(done)) => {
                    first |= *done > sent_at;
                    continue;
                }
                // A carrier never settled: no longer in flight, so taken as answered when it timed out.
                Some(Summary::Flying(c)) => match c.iter().find(|(_, t)| at - t > UPSTREAM_TIMEOUT)
                {
                    Some((_, t)) => Summary::Answered(t + UPSTREAM_TIMEOUT),
                    None => Summary::Flying(c.clone()),
                },
            };
            match summary {
                Summary::Flying(mut c) if !mine.contains(&key) => {
                    c.push((request_id.to_string(), at));
                    mine.push(key.clone());
                    state.summaries.insert(key, Summary::Flying(c));
                    first = true;
                }
                Summary::Flying(_) => first = true, // (this request's own, read again at its build)
                Summary::Answered(done) => {
                    first |= done > sent_at;
                    state.summaries.insert(key, Summary::Answered(done));
                }
            }
        }
        if !mine.is_empty() {
            state.summaries_first.insert(request_id.to_string(), mine);
        }
        first
    }

    /// `PrefixwiseProxy._settle_summaries`: the request that carried compaction summaries as a compaction is over.
    /// Answered, they are seen. Failed upstream (a 529 on the compaction request, then the retry) or never judged
    /// ([`Recorder::forget`]), it no longer carries them, and once no other request in flight does they are
    /// forgotten, so the client's retry is judged the compaction, not a history edit (#235).
    fn settle_summaries(state: &mut State, request_id: &str, answered: bool, done_at: f64) {
        for key in state.summaries_first.remove(request_id).unwrap_or_default() {
            let Some(Summary::Flying(carriers)) = state.summaries.get(&key) else {
                continue;
            };
            if answered {
                state.summaries.insert(key, Summary::Answered(done_at));
                continue;
            }
            let rest: Vec<(String, f64)> = carriers
                .iter()
                .filter(|(r, _)| r != request_id)
                .cloned()
                .collect();
            if rest.is_empty() {
                state.summaries.remove(&key);
            } else {
                state.summaries.insert(key, Summary::Flying(rest));
            }
        }
    }

    /// Whether a turn's request failed upstream (record_failure's own test): an error status, or a failure the
    /// answer did not carry other than `not_recorded` (an error event, a stream cut off). A 200 the edge could not
    /// record was answered.
    fn failed_upstream(turn: &Turn) -> bool {
        turn.response.status >= 400
            || turn
                .response
                .error
                .as_deref()
                .is_some_and(|e| e != "not_recorded")
    }

    /// The request is sent: what this edge's other requests say about it is set now (another request with its
    /// prefix still waiting, another session's write). Call it as the request goes to the provider, with the
    /// request id the turn will carry; [`Recorder::build`] then takes these facts, and the body and headers read
    /// here (it does not read them again, so `request` must be the turn's request, with the turn's headers). A turn built without it is judged as sent when it
    /// completed, as Prefixwise's after-the-fact recorders (`prefixwise.wrap`, the LiteLLM callback) judge it.
    pub fn sent(&self, request: &Request) {
        let body = request.body.read();
        let p = self.prepare(
            request.provider,
            &body,
            &request.headers,
            &request.request_id,
            request.sent_at,
        );
        let mut facts = self.facts_of(request.provider, &p);
        facts.sent_at = Some(request.sent_at);
        let mut state = lock(&self.state);
        state.prefixes.sent(
            &mut facts,
            &request.request_id,
            &p.session_id,
            request.sent_at,
        );
        // What was read is kept for the turn's build (the same request: see above), within PARSED_BYTES.
        let bytes = request.body.known_len();
        let parsed = (bytes > 0 && state.parsed_bytes + bytes <= PARSED_BYTES).then(|| {
            Box::new(Parsed {
                body: body.into_owned(),
                prepared: p,
                bytes,
            })
        });
        state.put_pending(request.request_id.clone(), Pending { facts, parsed });
    }

    /// The provider's answer began (its status and headers came back): the request no longer counts as in flight
    /// for requests sent after this.
    pub fn started(&self, request_id: &str) {
        let mut state = lock(&self.state);
        let key = state
            .pending
            .get(request_id)
            .and_then(|p| p.facts.prefix_key.clone());
        state.prefixes.started(key.as_deref(), request_id);
    }

    /// The request's turn will not be judged (shed, or dropped before its build), answered or not: it is no longer in
    /// flight, its write (if any) is not claimed for other sessions, and the compaction summaries it carried as a
    /// compaction are let go, so the next turn that carries them is the compaction (#391). True when [`Recorder::sent`]
    /// had told of it.
    pub(crate) fn forget(&self, request_id: &str) -> bool {
        let mut state = lock(&self.state);
        Self::settle_summaries(&mut state, request_id, false, 0.0);
        let Some(p) = state.take_pending(request_id) else {
            return false;
        };
        state.prefixes.released(&p.facts, request_id, None);
        true
    }

    /// The turn's record. Never panics on any JSON body; an unreadable one gives a record with fewer facts.
    pub fn build(&self, turn: &Turn) -> TurnRecord {
        let key = self.fingerprinter.key();
        let (provider, api) = (turn.provider, turn.api);
        let request_id = turn.request_id.clone().unwrap_or_else(random_uuid);
        let (pending, parsed) = match lock(&self.state).take_pending(&request_id) {
            Some(Pending { facts, parsed }) => (Some(facts), parsed),
            None => (None, None),
        };
        // The body as Recorder::sent read it, or read now.
        let read;
        let fresh;
        let (body, p): (&Value, &Prepared) = match &parsed {
            Some(x) => (&x.body, &x.prepared),
            None => {
                read = turn.body.read();
                let at = if pending.is_some() {
                    turn.sent_at
                } else {
                    turn.done_at
                };
                fresh = self.prepare(provider, &read, &turn.headers, &request_id, at);
                (&*read, &fresh)
            }
        };
        let Prepared {
            given,
            session_id,
            session_is_user,
            task_id,
            agent_id,
            flagged,
            forward,
            thread,
            judge_body,
            ctx_model,
            ..
        } = p;
        // Judged now, not at its send: a host builds a turn once the client has the answer, so the next turn can be
        // sent before this conversation's compaction turn is built. Its summary is then still in flight at that
        // send, and only a summary answered after this request was sent leaves it the compaction (review of #358).
        let compaction =
            *flagged || self.compacted(session_id, body, &request_id, turn.done_at, turn.sent_at);
        let (session_id, ctx_model) = (session_id.clone(), ctx_model.clone());
        let judged = judge_body.as_ref().unwrap_or(forward);
        let thread_lane = thread.is_some();
        let mut facts = match pending {
            Some(facts) => facts,
            // Not told when it was sent: judged as of when it ended, as Prefixwise's after-the-fact recorders
            // judge (sdk.Recorder: prepare at the end, then the send time set on its facts, from which what this
            // turn leaves for later turns is timed).
            None => {
                let mut facts = self.facts_of(provider, p);
                lock(&self.state)
                    .prefixes
                    .sent(&mut facts, &request_id, &session_id, turn.done_at);
                facts.sent_at = Some(turn.sent_at);
                facts
            }
        };

        // -- the response (finalize / record_failure) --
        let status = turn.response.status as i64;
        let payload = turn.response.payload.read().into_owned();
        let mut failed = status >= 400 || turn.response.error.is_some();
        let mut usage = Value::Object(Map::new());
        let mut blocks = Vec::new();
        let mut error = None;
        let mut fallback: Option<String> = None;
        if failed {
            error = Some(self.failure_kind(turn, &payload, status));
        } else {
            // finalize, then _record. A response Python cannot read (a payload that is not an object, a usage
            // value its int() refuses) makes the Python edge record the turn as `not_recorded` instead: so here.
            let mut read = || -> PyResult<(Value, Vec<BlockFingerprint>)> {
                let mut usage = or_empty(dget(&payload, "usage")?);
                normalize_usage(provider, &usage)?;
                let pairs = extract_blocks(judged, provider);
                let mut blocks =
                    crate::fingerprint_pairs(&self.fingerprinter, provider, judged, &pairs);
                if thread_lane {
                    for ((role, value), fp) in pairs.iter().zip(blocks.iter_mut()) {
                        if role == "messages"
                            && py::get(value, "role").and_then(Value::as_str) == Some("assistant")
                        {
                            fp.rendered = self.fingerprinter.rendered_hash(value);
                        }
                    }
                }
                if provider == Provider::Anthropic {
                    if let Some(entry) = fallback_entry(&payload) {
                        let answered = py::get(&entry, "model")
                            .filter(|m| py::truthy(m))
                            .or_else(|| py::get(&payload, "model").filter(|m| py::truthy(m)))
                            .map(py::str_of);
                        fallback = Some(answered.unwrap_or_default());
                        if let (Some(u), Some(e)) = (usage.as_object_mut(), entry.as_object()) {
                            let mut merged = false;
                            for k in USAGE_COUNTS {
                                if let Some(v) = e.get(k) {
                                    u.insert(k.into(), v.clone());
                                    merged = true;
                                }
                            }
                            if merged {
                                normalize_usage(provider, &usage)?;
                            }
                        }
                    }
                }
                let writes = cache_writes(provider, &usage)?;
                if py::truthy(&usage) {
                    usage_facts(&mut facts, provider, &usage, writes)?;
                }
                Ok((usage, blocks))
            };
            match read() {
                Ok((u, b)) => (usage, blocks) = (u, b),
                Err(_) => {
                    failed = true;
                    error = Some("not_recorded".to_string());
                }
            }
        }
        facts.done_at = Some(turn.done_at);
        // Its summaries are seen once it is answered, and let go if it failed upstream (record_failure).
        Self::settle_summaries(
            &mut lock(&self.state),
            &request_id,
            !Self::failed_upstream(turn),
            turn.done_at,
        );
        let fell_back = fallback.as_deref().is_some_and(|f| !f.is_empty());
        let model = if fell_back {
            fallback.clone().unwrap_or_default()
        } else {
            ctx_model.clone()
        };
        let response_model = if fell_back {
            Some(model.clone())
        } else if failed {
            None
        } else {
            py::get(&payload, "model")
                .filter(|m| py::truthy(m))
                .map(py::str_of)
        };
        let response_id = if failed {
            None
        } else {
            py::get(&payload, "id").cloned().filter(|v| !v.is_null())
        };
        let native_reason = if failed || !py::truthy(&payload) {
            None
        } else {
            native_reason(&payload)
        };
        let params_of = judge_body.as_ref().unwrap_or(body);
        let breakpoint_body = match &judge_body {
            Some(j) if py::truthy(j) => j,
            _ => forward,
        };
        // No longer in flight; and when it succeeded, its prefix is one other sessions may find cached.
        lock(&self.state).prefixes.released(
            &facts,
            &request_id,
            (!failed).then_some(session_id.as_str()),
        );
        TurnRecord {
            provider,
            api,
            model,
            session_id,
            agent_id: agent_id.clone(),
            request_id,
            task_id: task_id.clone(),
            session_is_user: *session_is_user,
            session_shared: given.is_none(),
            fork_of: p.fork_of.clone(),
            compaction_event: compaction,
            stream: py::opt_truthy(py::get(body, "stream")),
            previous_response_id: if api == Api::Responses {
                py::get(body, "previous_response_id")
                    .filter(|v| py::truthy(v))
                    .map(py::str_of)
            } else {
                None
            },
            thread_start_unseen: thread.as_deref() == Some("continue"),
            blocks,
            params: params(
                params_of,
                key,
                provider == Provider::OpenAi && api == Api::Responses,
            ),
            has_breakpoint: has_cache_breakpoint(breakpoint_body),
            ttl_seconds: cache_ttl_seconds(
                provider,
                judge_body.as_ref().unwrap_or(body),
                p.cache_ttl.as_deref(),
            ),
            facts,
            team: p.team.clone(),
            org: p.org.clone(),
            project: p.project.clone(),
            tag: p.tag.clone(),
            edge: Some(self.edge.clone()),
            sent_at: turn.sent_at,
            status,
            error,
            shed: None,
            usage,
            response_model,
            fallback_from: fallback.map(|_| ctx_model),
            response_id,
            native_reason,
            ttft_ms: if py::opt_truthy(py::get(body, "stream")) {
                turn.first_byte_ms.and_then(crate::record::ttft_ms_of)
            } else {
                None
            },
            latency_ms: turn.latency_ms,
            overhead_ms: turn.overhead_ms,
            done_at: turn.done_at,
        }
    }

    /// The record of a turn shed under load ([`crate::Edge`] past its high-water mark): its usage, timing and labels,
    /// no fingerprints, with `shed` set to `rate`, the share of turns being shed. The request body is never read:
    /// the session, agent, task and owner come from the headers only (a session the body alone names is recorded
    /// as `default`), the model from the answer. A failed turn is recorded as a failure, as [`Recorder::build`]
    /// records it.
    pub fn shed(&self, turn: &Turn, rate: f64) -> TurnRecord {
        let header = |name: &str| {
            turn.headers
                .iter()
                .rev()
                .find(|(k, _)| k.eq_ignore_ascii_case(name))
                .map(|(_, v)| v.as_str())
        };
        let id_header = |name: &str| {
            header(name).filter(|v| !v.is_empty() && v.chars().count() <= MAX_ID_CHARS)
        };
        let openhands_root = short_id(
            header(OPENHANDS_ROOT)
                .map(|v| Value::String(v.into()))
                .as_ref(),
        );
        let given: Option<String> = id_header("x-prefixwise-session-id")
            .or_else(|| header("thread-id").filter(|v| !v.is_empty()))
            .or_else(|| header("session-id").filter(|v| !v.is_empty()))
            .map(String::from)
            .or_else(|| {
                short_id(
                    header("x-claude-code-session-id")
                        .map(|v| Value::String(v.into()))
                        .as_ref(),
                )
            })
            .or_else(|| openhands_root.clone())
            .or_else(|| id_header("x-session-id").map(String::from));
        let request_id = turn.request_id.clone().unwrap_or_else(random_uuid);
        // Not judged, so the next turn is compared with the one before this. If this was its conversation's
        // compaction, the next turn's prompt holds the rewrite: that turn is the compaction then (#391).
        self.forget(&request_id);
        let status = turn.response.status as i64;
        let payload = turn.response.payload.read();
        let mut error = (status >= 400 || turn.response.error.is_some())
            .then(|| self.failure_kind(turn, &payload, status));
        let mut usage = Value::Object(Map::new());
        if error.is_none() {
            let read = || -> PyResult<Value> {
                let usage = or_empty(dget(&payload, "usage")?);
                normalize_usage(turn.provider, &usage)?;
                Ok(usage)
            };
            match read() {
                Ok(u) => usage = u,
                Err(_) => error = Some("not_recorded".to_string()),
            }
        }
        let failed = error.is_some();
        let answered = py::get(&payload, "model")
            .filter(|m| py::truthy(m))
            .map(py::str_of);
        let facts = Facts {
            sent_at: Some(turn.sent_at),
            done_at: Some(turn.done_at),
            ..Facts::default()
        };
        TurnRecord {
            provider: turn.provider,
            api: turn.api,
            model: answered.clone().unwrap_or_else(|| "unknown".into()),
            session_shared: given.is_none(),
            session_id: given.unwrap_or_else(|| "default".into()),
            agent_id: id_header("x-prefixwise-agent-id")
                .unwrap_or("proxy")
                .to_string(),
            request_id,
            task_id: id_header("x-prefixwise-task-id")
                .map(String::from)
                .or(openhands_root),
            session_is_user: false,
            fork_of: None,
            compaction_event: false,
            stream: false,
            previous_response_id: None,
            thread_start_unseen: false,
            blocks: Vec::new(),
            params: Vec::new(),
            has_breakpoint: false,
            ttl_seconds: None,
            facts,
            team: owner_label(header("x-prefixwise-team")),
            org: owner_label(header("x-prefixwise-org")),
            project: owner_label(header("x-prefixwise-project")),
            tag: owner_label(header("x-prefixwise-tag")),
            edge: Some(self.edge.clone()),
            sent_at: turn.sent_at,
            status,
            error,
            shed: (!failed).then_some(rate),
            usage,
            response_model: if failed { None } else { answered },
            fallback_from: None,
            response_id: if failed {
                None
            } else {
                py::get(&payload, "id").cloned().filter(|v| !v.is_null())
            },
            native_reason: None,
            ttft_ms: None,
            latency_ms: turn.latency_ms,
            overhead_ms: turn.overhead_ms,
            done_at: turn.done_at,
        }
    }

    /// A failed turn's error label (record_failure): the gateway's, the error body's type, or `http_<status>`.
    fn failure_kind(&self, turn: &Turn, payload: &Value, status: i64) -> String {
        let err = match py::get(payload, "error") {
            Some(e @ Value::Object(_)) => e.clone(),
            _ => Value::Object(Map::new()),
        };
        let kind = turn
            .response
            .error
            .as_deref()
            .map(failure_label)
            .unwrap_or_else(|| {
                py::get(&err, "type")
                    .filter(|t| py::truthy(t))
                    .map(py::str_of)
                    .unwrap_or_else(|| format!("http_{status}"))
            });
        kind.chars().take(80).collect()
    }
}

/// A failure's label as recorded: letters, digits and `_ . : -`, 80 characters at most; anything else is
/// `upstream_error`.
fn failure_label(label: &str) -> String {
    let plain = (1..=80).contains(&label.len())
        && label
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ':' | '-'));
    if plain {
        label.to_string()
    } else {
        "upstream_error".to_string()
    }
}

/// `_short_id`: a client's own id field when it is a usable string.
fn short_id(v: Option<&Value>) -> Option<String> {
    match v {
        Some(Value::String(s)) if !s.is_empty() && s.chars().count() <= MAX_ID_CHARS => {
            Some(s.clone())
        }
        _ => None,
    }
}

/// The conversation id Claude Code packs into Anthropic's `metadata.user_id` (a JSON string).
fn claude_code_session(user_id: Option<&Value>) -> Option<String> {
    let s = user_id
        .and_then(Value::as_str)
        .filter(|s| s.starts_with('{'))?;
    let data: Value = crate::json::from_str(s).ok()?;
    short_id(py::get(&data, "session_id"))
}

fn fallback_entry(payload: &Value) -> Option<Value> {
    let iterations = py::get(payload, "usage")
        .and_then(|u| py::get(u, "iterations"))
        .and_then(Value::as_array)?;
    iterations
        .iter()
        .rev()
        .find(|e| py::get(e, "type").and_then(Value::as_str) == Some("fallback_message"))
        .cloned()
}

/// The provider's own cache-miss reason (Anthropic's `diagnostics`, OpenAI's `prompt_cache_diagnostics`).
fn native_reason(payload: &Value) -> Option<String> {
    let usage = py::get(payload, "usage");
    let candidates = [
        py::get(payload, "prompt_cache_diagnostics"),
        py::get(payload, "diagnostics"),
        usage.and_then(|u| py::get(u, "prompt_cache_diagnostics")),
    ];
    for diag in candidates.into_iter().flatten().filter(|d| d.is_object()) {
        match py::get(diag, "cache_miss_reason") {
            Some(m @ Value::Object(_)) if py::opt_truthy(py::get(m, "type")) => {
                return Some(py::str_of(&m["type"]));
            }
            Some(Value::String(s)) if !s.is_empty() => return Some(s.clone()),
            _ => {}
        }
        if let Some(r) = py::get(diag, "reason").filter(|r| py::truthy(r)) {
            return Some(py::str_of(r));
        }
    }
    None
}

/// `has_cache_breakpoint`: Anthropic cache_control anywhere a marker can be.
fn has_cache_breakpoint(body: &Value) -> bool {
    if py::opt_truthy(py::get(body, "cache_control")) {
        return true;
    }
    ["tools", "system", "messages"].iter().any(|k| {
        let mut out = Vec::new();
        if let Some(v) = py::get(body, k) {
            cache_markers(v, &mut out);
        }
        !out.is_empty()
    })
}

/// `cache_ttl_seconds`: the cache lifetime that applies to this request, or None if not known.
fn cache_ttl_seconds(provider: Provider, body: &Value, header: Option<&str>) -> Option<f64> {
    // Python's float(): `1_000`, digits of any script. A value that is not finite (nan, inf) is ignored here; the
    // Python edge would write it as NaN or Infinity, which JSON from this crate cannot hold.
    if let Some(x) = header
        .filter(|h| !h.is_empty())
        .and_then(py::float_str)
        .filter(|x| x.is_finite())
    {
        return Some(x);
    }
    match provider {
        Provider::Anthropic => {
            let mut markers = Vec::new();
            if let Some(Value::Object(top)) = py::get(body, "cache_control") {
                if !top.is_empty() {
                    markers.push(top);
                }
            }
            for k in ["tools", "system", "messages"] {
                if let Some(v) = py::get(body, k) {
                    cache_markers(v, &mut markers);
                }
            }
            let one_hour = markers
                .iter()
                .any(|m| m.get("ttl").and_then(Value::as_str) == Some("1h"));
            Some(if one_hour { 3600.0 } else { 300.0 })
        }
        Provider::OpenAi => (py::get(body, "prompt_cache_retention").and_then(Value::as_str)
            == Some("24h"))
        .then_some(86400.0),
    }
}

/// A random version-4 UUID (from std's randomly seeded hasher: no extra dependency).
pub fn random_uuid() -> String {
    let SegmentSalt { key, .. } = SegmentSalt::random();
    let mut b: Vec<u8> = key[..16].to_vec();
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let h = hex(&b);
    format!(
        "{}-{}-{}-{}-{}",
        &h[..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failure_label_carries_no_text() {
        assert_eq!(failure_label("upstream_dropped"), "upstream_dropped");
        assert_eq!(failure_label("overloaded_error"), "overloaded_error");
        assert_eq!(
            failure_label("Your prompt about Acme's merger was refused"),
            "upstream_error"
        );
    }

    #[test]
    fn a_random_request_id_is_a_v4_uuid() {
        let id = random_uuid();
        assert_eq!(id.len(), 36);
        assert_eq!(&id[14..15], "4");
        assert_ne!(id, random_uuid());
    }
}
