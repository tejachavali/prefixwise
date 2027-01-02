//! The turn record and its wire form (records.TurnRecord.to_dict()), and the request-side rules the Python edge
//! applies before building one (proxy.PrefixwiseProxy.prepare and _record).

use crate::json::{Map, Number, Value};

use crate::blocks::{Api, Provider};
use crate::facts::{plain_label, Facts};
use crate::fingerprint::BlockFingerprint;
use crate::py;
use crate::pyjson::{self, float_value, Style};

pub const RECORD_VERSION: i64 = 1;
const UNSPACED_TAG: &str = "unspaced:";
const SEGMENTS_TAG: &str = "segments:";
const HEAD_TAG: &str = "head:";
const FIRST_AT_TAG: &str = "first_at:";
/// A streamed answer's time to its first bytes (records.TTFT_TAG): on a judged turn's first block, never a carrier.
const TTFT_TAG: &str = "ttft:";
const TTFT_MAX_MS: u64 = 999_999_999;

/// A time to first byte as a record carries it (records.ttft_ms_of): whole milliseconds, cut, at most
/// 999,999,999; None when it is not a finite number of 0 or more.
pub fn ttft_ms_of(ms: f64) -> Option<u64> {
    (ms.is_finite() && ms >= 0.0).then(|| (ms as u64).min(TTFT_MAX_MS))
}
const INSTRUCTIONS_TAG: &str = "instructions:top-level";
const WAITED_TAG: &str = "waited:";
const WAIT_TOOL_TAG: &str = "wait-tool:";
const PAUSED_TAG: &str = "paused:";
const CUTS_TAG: &str = "cuts:";
const RESUMPTION_FIRST_TAG: &str = "resumption-first:";
const CARRIER_ROLE: &str = "carrier";
const ZERO: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const WAITED_LABELS: [&str; 6] = [
    "message",
    "tool",
    "person",
    "parent_agent",
    "agent",
    "background_task",
];

/// The request parameters that change the rendered prompt (records.PARAM_KEYS), carried as digests.
pub const PARAM_KEYS: [&str; 19] = [
    "tool_choice",
    "thinking",
    "reasoning",
    "output_format",
    "output_config",
    "context_management",
    "response_format",
    "extra_key",
    "text_format",
    "text",
    "verbosity",
    "chat_template_kwargs",
    "chat_template",
    "reasoning_effort",
    "mm_processor_kwargs",
    "media_io_kwargs",
    "lora_path",
    "documents",
    "continue_final_message",
];

/// One turn as the collector reads it. Built by [`crate::Edge::build`]; sent as [`TurnRecord::to_wire_string`].
#[derive(Clone, Debug, PartialEq)]
pub struct TurnRecord {
    pub provider: Provider,
    pub api: Api,
    pub model: String,
    pub session_id: String,
    pub agent_id: String,
    pub request_id: String,
    pub task_id: Option<String>,
    pub session_is_user: bool,
    pub session_shared: bool,
    pub fork_of: Option<String>,
    pub compaction_event: bool,
    pub stream: bool,
    pub previous_response_id: Option<String>,
    pub thread_start_unseen: bool,
    pub blocks: Vec<BlockFingerprint>,
    /// Parameter name -> digest, in PARAM_KEYS order.
    pub params: Vec<(String, String)>,
    pub has_breakpoint: bool,
    pub ttl_seconds: Option<f64>,
    pub facts: Facts,
    pub team: Option<String>,
    pub org: Option<String>,
    pub project: Option<String>,
    /// What the caller marked the request as (`x-prefixwise-tag`): an experiment, a prompt version, a rollout.
    pub tag: Option<String>,
    pub edge: Option<String>,
    pub sent_at: f64,
    pub status: i64,
    pub error: Option<String>,
    /// Shed under load: the edge skipped this turn's fingerprints, as it did for this share of turns (0 < shed <= 1)
    /// while its builder's queue was past its high-water mark. No blocks; usage, timing and labels only. None on a
    /// judged turn (and then not sent).
    pub shed: Option<f64>,
    /// The provider's usage object, as it came (token counts only).
    pub usage: Value,
    pub response_model: Option<String>,
    pub fallback_from: Option<String>,
    /// The response's id, as the provider wrote it (a string from every known provider).
    pub response_id: Option<Value>,
    pub native_reason: Option<String>,
    /// A streamed answer's whole milliseconds to its first bytes ([`ttft_ms_of`]); sent on a judged turn only.
    pub ttft_ms: Option<u64>,
    pub latency_ms: Option<f64>,
    pub overhead_ms: Option<f64>,
    pub done_at: f64,
}

fn s(x: &str) -> Value {
    Value::String(x.to_string())
}

fn opt_s(x: &Option<String>) -> Value {
    x.as_ref().map_or(Value::Null, |v| s(v))
}

fn opt_f(x: Option<f64>) -> Value {
    x.map_or(Value::Null, float_value)
}

fn int(x: i64) -> Value {
    Value::Number(Number::from(x))
}

/// An owner label as the row keeps it (records.owner_label): a plain label, else nothing.
pub fn owner_label(v: Option<&str>) -> Option<String> {
    v.filter(|x| plain_label(x)).map(String::from)
}

/// An edge's name and version (records.valid_edge): `name` or `name/version`.
pub fn valid_edge(v: &str) -> bool {
    let ok = |part: &str, extra: &[char]| {
        (1..=64).contains(&part.chars().count())
            && part.chars().all(|c| {
                c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-') || extra.contains(&c)
            })
    };
    match v.split_once('/') {
        None => ok(v, &[]),
        Some((name, version)) => ok(name, &[]) && ok(version, &['+']),
    }
}

fn valid_waited_on(label: &str) -> bool {
    match label.strip_prefix("tool:") {
        Some(name) => plain_label(name),
        None => WAITED_LABELS.contains(&label),
    }
}

impl TurnRecord {
    pub fn failed(&self) -> bool {
        self.status >= 400 || self.error.is_some()
    }

    fn facts_value(&self) -> Map<String, Value> {
        let f = &self.facts;
        let mut m = Map::new();
        m.insert("provider".into(), s(&f.provider));
        m.insert("model".into(), s(&f.model));
        m.insert("prefix_key".into(), opt_s(&f.prefix_key));
        m.insert(
            "prefix_key_canonical".into(),
            opt_s(&f.prefix_key_canonical),
        );
        m.insert("prefix_key_masked".into(), opt_s(&f.prefix_key_masked));
        m.insert(
            "prefix_key_masked_time".into(),
            opt_s(&f.prefix_key_masked_time),
        );
        m.insert(
            "prefix_key_masked_id".into(),
            opt_s(&f.prefix_key_masked_id),
        );
        m.insert("sys_end".into(), int(f.sys_end));
        m.insert(
            "breakpoints".into(),
            Value::Array(f.breakpoints.iter().map(|b| int(*b)).collect()),
        );
        m.insert("n_pos".into(), int(f.n_pos));
        m.insert(
            "msgs".into(),
            Value::Array(f.msgs.iter().map(|x| s(x)).collect()),
        );
        m.insert(
            "nothink".into(),
            Value::Array(f.nothink.iter().map(|x| s(x)).collect()),
        );
        m.insert("had_thinking".into(), Value::Bool(f.had_thinking));
        m.insert("all_1h".into(), Value::Bool(f.all_1h));
        m.insert("server_tools".into(), Value::Bool(f.server_tools));
        m.insert("cache_key".into(), opt_s(&f.cache_key));
        m.insert("sent_at".into(), opt_f(f.sent_at));
        m.insert("done_at".into(), opt_f(f.done_at));
        m.insert("write_5m".into(), int(f.write_5m));
        m.insert("write_1h".into(), int(f.write_1h));
        m.insert("cache_write".into(), int(f.cache_write));
        m.insert("prompt_tokens".into(), int(f.prompt_tokens));
        m.insert("completion_tokens".into(), int(f.completion_tokens));
        m.insert("fanout_age".into(), opt_f(f.fanout_age));
        m.insert("shared_age".into(), opt_f(f.shared_age));
        m.insert(
            "shared_write_pos".into(),
            f.shared_write_pos.map(int).unwrap_or(Value::Null),
        );
        m.insert("volatile_shared_age".into(), opt_f(f.volatile_shared_age));
        m.insert(
            "volatile_shared_wrote".into(),
            Value::Bool(f.volatile_shared_wrote),
        );
        m.insert(
            "volatile_shared_kind".into(),
            opt_s(&f.volatile_shared_kind),
        );
        // Left out when false, so an older collector still reads the record (TurnRecord.to_dict).
        for (name, on) in [
            ("session_unprotected", f.session_unprotected),
            ("no_prefix_cache", f.no_prefix_cache),
            ("continuation", f.continuation),
        ] {
            if on {
                m.insert(name.into(), Value::Bool(true));
            }
        }
        // instructions, waited_on, resumption_first and wait_tool travel in `volatile` (below), never as facts keys.
        m
    }

    fn block_value(b: &BlockFingerprint) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("role".into(), s(&b.role));
        m.insert("index".into(), int(b.index as i64));
        m.insert("raw".into(), s(&b.raw));
        m.insert("canonical".into(), s(&b.canonical));
        m.insert("masked".into(), s(&b.masked));
        m.insert("byte_length".into(), int(b.byte_length as i64));
        m.insert("hmac".into(), Value::Bool(b.hmac));
        let mut volatile: Vec<Value> = b.volatile.iter().map(|k| s(k)).collect();
        m.insert("token_estimate".into(), Value::Null);
        if b.rebuilt {
            m.insert("rebuilt".into(), Value::Bool(true));
        }
        if !b.rendered.is_empty() {
            m.insert("rendered".into(), s(&b.rendered));
        }
        if !b.unspaced.is_empty() {
            volatile.push(s(&format!("{UNSPACED_TAG}{}", b.unspaced)));
        }
        if !b.segments.is_empty() {
            volatile.push(s(&format!("{SEGMENTS_TAG}{}", b.segments)));
        }
        if !b.head.is_empty() {
            volatile.push(s(&format!("{HEAD_TAG}{}", b.head)));
        }
        if b.paused {
            volatile.push(s(PAUSED_TAG));
        }
        if !b.cuts.is_empty() {
            volatile.push(s(&format!("{CUTS_TAG}{}", b.cuts)));
        }
        if !b.first_at.is_empty() {
            volatile.push(s(&format!("{FIRST_AT_TAG}{}", b.first_at)));
        }
        // (`volatile` sits between hmac and token_estimate in the dataclass)
        let mut ordered = Map::new();
        for (k, v) in m {
            if k == "token_estimate" {
                ordered.insert(
                    "volatile".into(),
                    Value::Array(std::mem::take(&mut volatile)),
                );
            }
            ordered.insert(k, v);
        }
        ordered
    }

    /// The record as `TurnRecord.to_dict()` makes it: key order, left-out defaults and the `volatile` tags.
    pub fn to_wire(&self) -> Value {
        let mut blocks: Vec<Map<String, Value>> =
            self.blocks.iter().map(Self::block_value).collect();
        fn push(block: &mut Map<String, Value>, tag: String) {
            if let Some(Value::Array(v)) = block.get_mut("volatile") {
                v.push(Value::String(tag));
            }
        }
        if self.facts.instructions && self.api == Api::Responses {
            if let Some(b) = blocks
                .iter_mut()
                .find(|b| b.get("role") == Some(&s("system")))
            {
                push(b, INSTRUCTIONS_TAG.into());
            }
        }
        if let Some(waited) = self
            .facts
            .waited_on
            .as_deref()
            .filter(|w| valid_waited_on(w))
        {
            if let Some(b) = blocks.last_mut() {
                push(b, format!("{WAITED_TAG}{waited}"));
            }
        }
        if self.facts.resumption_first {
            if let Some(b) = blocks.first_mut() {
                push(b, RESUMPTION_FIRST_TAG.into());
            }
        }
        if let Some(tool) = self
            .facts
            .wait_tool
            .as_deref()
            .filter(|t| matches!(*t, "declared" | "answered"))
        {
            if let Some(b) = blocks.first_mut() {
                push(b, format!("{WAIT_TOOL_TAG}{tool}"));
            }
        }
        let mut tags = Vec::new();
        for (name, value) in [
            ("team", &self.team),
            ("org", &self.org),
            ("project", &self.project),
            ("tag", &self.tag),
            ("edge", &self.edge),
        ] {
            if let Some(v) = value {
                let ok = if name == "edge" {
                    valid_edge(v)
                } else {
                    plain_label(v)
                };
                if ok {
                    tags.push(format!("{name}:{v}"));
                }
            }
        }
        if let Some(ms) = self
            .ttft_ms
            .filter(|_| !self.failed() && self.shed.is_none())
        {
            if let Some(b) = blocks.first_mut() {
                push(b, format!("{TTFT_TAG}{ms}"));
            }
        }
        if !tags.is_empty() && blocks.is_empty() && (self.failed() || self.shed.is_some()) {
            let mut carrier = Map::new();
            carrier.insert("role".into(), s(CARRIER_ROLE));
            carrier.insert("index".into(), int(0));
            for h in ["raw", "canonical", "masked"] {
                carrier.insert(h.into(), s(ZERO));
            }
            carrier.insert("byte_length".into(), int(0));
            carrier.insert("volatile".into(), Value::Array(vec![]));
            blocks.push(carrier);
        }
        if let Some(b) = blocks.first_mut() {
            for t in tags {
                push(b, t);
            }
        }

        let mut d = Map::new();
        d.insert("provider".into(), s(self.provider.as_str()));
        d.insert("api".into(), s(self.api.as_str()));
        d.insert("model".into(), s(&self.model));
        d.insert("session_id".into(), s(&self.session_id));
        d.insert("agent_id".into(), s(&self.agent_id));
        d.insert("request_id".into(), s(&self.request_id));
        d.insert("task_id".into(), opt_s(&self.task_id));
        d.insert("session_is_user".into(), Value::Bool(self.session_is_user));
        if self.session_shared {
            d.insert("session_shared".into(), Value::Bool(true));
        }
        d.insert("fork_of".into(), opt_s(&self.fork_of));
        d.insert(
            "compaction_event".into(),
            Value::Bool(self.compaction_event),
        );
        d.insert("stream".into(), Value::Bool(self.stream));
        d.insert(
            "previous_response_id".into(),
            opt_s(&self.previous_response_id),
        );
        if self.thread_start_unseen {
            d.insert("thread_start_unseen".into(), Value::Bool(true));
        }
        d.insert(
            "blocks".into(),
            Value::Array(blocks.into_iter().map(Value::Object).collect()),
        );
        d.insert(
            "params".into(),
            Value::Object(self.params.iter().map(|(k, v)| (k.clone(), s(v))).collect()),
        );
        d.insert("has_breakpoint".into(), Value::Bool(self.has_breakpoint));
        d.insert("ttl_seconds".into(), opt_f(self.ttl_seconds));
        d.insert("facts".into(), Value::Object(self.facts_value()));
        d.insert("fixes_applied".into(), Value::Array(vec![]));
        d.insert("sent_at".into(), float_value(self.sent_at));
        d.insert("engine".into(), Value::Null);
        d.insert("engine_caches".into(), int(1));
        d.insert("engine_verdict".into(), Value::Null);
        d.insert("engine_block".into(), Value::Null);
        d.insert("status".into(), int(self.status));
        d.insert("error".into(), opt_s(&self.error));
        if let Some(rate) = self.shed {
            d.insert("shed".into(), float_value(rate));
        }
        d.insert("usage".into(), self.usage.clone());
        d.insert("response_model".into(), opt_s(&self.response_model));
        if self.fallback_from.is_some() {
            d.insert("fallback_from".into(), opt_s(&self.fallback_from));
        }
        d.insert(
            "response_id".into(),
            self.response_id.clone().unwrap_or(Value::Null),
        );
        d.insert("native_reason".into(), opt_s(&self.native_reason));
        d.insert("latency_ms".into(), opt_f(self.latency_ms));
        d.insert("overhead_ms".into(), opt_f(self.overhead_ms));
        d.insert("done_at".into(), float_value(self.done_at));
        d.insert("version".into(), int(RECORD_VERSION));
        Value::Object(d)
    }

    /// The wire bytes: `json.dumps(record.to_dict())`, as the Python edge sends it.
    pub fn to_wire_string(&self) -> String {
        pyjson::dumps(&self.to_wire(), Style::DEFAULT)
    }
}

/// `param_fingerprint`: a parameter's value as a 32-character digest of its canonical JSON.
pub fn param_fingerprint(value: &Value, key: Option<&[u8]>) -> String {
    crate::fingerprint::digest(
        pyjson::dumps(value, Style::SORTED_COMPACT_ASCII).as_bytes(),
        key,
    )[..32]
        .to_string()
}

/// A Responses-API `tool_choice` that leaves OpenAI's cached prefix as it was (records.cache_neutral_tool_choice):
/// "auto", "none" or `allowed_tools`. OpenAI's prompt-caching guide recommends both instead of removing tools,
/// and lists neither among the fields that change the prefix.
pub fn cache_neutral_tool_choice(v: &Value) -> bool {
    match v {
        Value::String(s) => s == "auto" || s == "none",
        Value::Object(_) => {
            matches!(py::get(v, "type"), Some(Value::String(t)) if t == "allowed_tools")
        }
        _ => false,
    }
}

/// The digests of the request's prompt-affecting parameters, in PARAM_KEYS order (records.prompt_params).
/// `responses`: a Responses-API request to OpenAI, where a cache-neutral tool_choice is left out.
pub fn params(body: &Value, key: Option<&[u8]>, responses: bool) -> Vec<(String, String)> {
    PARAM_KEYS
        .iter()
        .filter_map(|k| {
            py::present(py::get(body, k))
                .filter(|v| !(responses && *k == "tool_choice" && cache_neutral_tool_choice(v)))
                .map(|v| (k.to_string(), param_fingerprint(v, key)))
        })
        .collect()
}
