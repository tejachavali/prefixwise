//! Splitting a request into blocks in prefix order (proxy.extract_blocks).
//!
//! Anthropic: tools, system, messages; cache markers removed; a string and a block holding only its type and text
//! written as one form; thinking dropped on models that drop it themselves. OpenAI Chat Completions: tools, the
//! leading system and developer messages, the conversation. OpenAI Responses: tools, instructions, the leading
//! system and developer items, the input items.

use std::sync::OnceLock;

use crate::json::{Map, Value};
use fancy_regex::Regex;

use crate::fingerprint::{cache_markers, without_cache_markers, RESUME_CUTS};
use crate::py;

/// The provider a request was sent to, by the shape of its API.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provider {
    /// Anthropic Messages (`/v1/messages`), or any server that speaks it.
    Anthropic,
    /// OpenAI Chat Completions or Responses, or any OpenAI-compatible server.
    OpenAi,
}

impl Provider {
    pub fn as_str(self) -> &'static str {
        match self {
            Provider::Anthropic => "anthropic",
            Provider::OpenAi => "openai",
        }
    }
}

/// Which API of the provider: Chat Completions (and Anthropic Messages) or Responses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Api {
    Chat,
    Responses,
}

impl Api {
    pub fn as_str(self) -> &'static str {
        match self {
            Api::Chat => "chat",
            Api::Responses => "responses",
        }
    }
}

/// Anthropic models that keep earlier turns' thinking in context (details.keeps_thinking). On the others the API
/// drops it, so a client that sends or omits it renders the same prompt.
pub fn keeps_thinking(model: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"opus-4-[5-9]|opus-[5-9]|sonnet-4-[6-9]|sonnet-[5-9]|haiku-5-5|haiku-[6-9]|fable|mythos")
            .expect("pattern")
    })
    .is_match(&model.to_lowercase())
    .unwrap_or(false)
}

const SYSTEM_ROLES: [&str; 2] = ["system", "developer"];

fn role_of(m: &Value) -> Option<&str> {
    py::get(m, "role").and_then(Value::as_str)
}

/// The request's blocks in prefix order, as `(role, value)`: what is fingerprinted.
pub fn extract_blocks(body: &Value, provider: Provider) -> Vec<(String, Value)> {
    let raw = extract_blocks_raw(body, provider);
    let mut blocks: Vec<(String, Value)> = raw
        .into_iter()
        .map(|(r, v)| (r, without_cache_markers(&v)))
        .collect();
    if provider == Provider::Anthropic {
        blocks = blocks
            .into_iter()
            .map(|(r, v)| {
                let v = anthropic_text_blocks(&r, v);
                (r, v)
            })
            .collect();
        let model = py::get(body, "model")
            .filter(|m| py::truthy(m))
            .map(py::str_of)
            .unwrap_or_default();
        if !keeps_thinking(&model) {
            blocks = blocks
                .into_iter()
                .map(|(r, v)| {
                    let v = without_thinking(v);
                    (r, v)
                })
                .collect();
        }
    }
    blocks
}

fn has_markers(value: &Value) -> bool {
    let mut out = Vec::new();
    cache_markers(value, &mut out);
    !out.is_empty()
}

/// `proxy.breakpoint_head`: (index in `extract_blocks`, role, value) of the message cut where the request's cache
/// entry ends, when it ends inside a message: the last cache marker sits on a content block of a message that is
/// not the message's last block. The value is normalised as `extract_blocks` normalises a message. Anthropic only.
pub fn breakpoint_head(body: &Value, provider: Provider) -> Option<(usize, String, Value)> {
    if provider != Provider::Anthropic || py::opt_truthy(py::get(body, "cache_control")) {
        return None;
    }
    let raw = extract_blocks_raw(body, provider);
    let last = (0..raw.len()).rev().find(|&k| has_markers(&raw[k].1))?;
    let (role, message) = &raw[last];
    if role != "messages" && role != "tool_results" {
        return None;
    }
    let map = message.as_object()?;
    let content = map.get("content")?.as_array()?;
    let j = (0..content.len()).rev().find(|&k| {
        matches!(
            content[k].as_object().and_then(|b| b.get("cache_control")),
            Some(Value::Object(_))
        )
    })?;
    if j + 1 == content.len() || has_markers(&Value::Array(content[j + 1..].to_vec())) {
        return None;
    }
    let mut cut = map.clone();
    cut.insert("content".into(), Value::Array(content[..=j].to_vec()));
    let mut value = anthropic_text_blocks(role, without_cache_markers(&Value::Object(cut)));
    let model = py::get(body, "model")
        .filter(|m| py::truthy(m))
        .map(py::str_of)
        .unwrap_or_default();
    if !keeps_thinking(&model) {
        value = without_thinking(value);
    }
    Some((last, role.clone(), value))
}

/// `proxy.resumption_marks` (Anthropic Resumable Messages, #428): (the index in `extract_blocks` of the paused
/// message, or None; the newest assistant message's cuts, as (index, value) pairs). A request that sends a
/// resumption token sends the paused turn's blocks in one assistant message at the end of `messages`: that message
/// is paused. A request that enables resumption (a `resumption` object, with or without a token) gets the cuts of
/// its newest assistant message after each of its last `RESUME_CUTS` content blocks but the last, each normalised
/// as `extract_blocks` normalises the whole message. The token is never read beyond its presence.
pub fn resumption_marks(body: &Value, provider: Provider) -> (Option<usize>, Vec<(usize, Value)>) {
    let resumption = match py::get(body, "resumption") {
        Some(r @ Value::Object(_)) if provider == Provider::Anthropic => r,
        _ => return (None, Vec::new()),
    };
    let raw = extract_blocks_raw(body, provider);
    let Some(newest) = (0..raw.len()).rev().find(|&k| {
        raw[k].0 == "messages" && raw[k].1.is_object() && role_of(&raw[k].1) == Some("assistant")
    }) else {
        return (None, Vec::new());
    };
    let token = py::get(resumption, "token").is_some_and(py::truthy);
    let paused = (newest + 1 == raw.len() && token).then_some(newest);
    let Some(map) = raw[newest].1.as_object() else {
        return (paused, Vec::new());
    };
    let content = match map.get("content") {
        Some(Value::Array(c)) if c.len() >= 2 => c,
        _ => return (paused, Vec::new()),
    };
    let model = py::get(body, "model")
        .filter(|m| py::truthy(m))
        .map(py::str_of)
        .unwrap_or_default();
    let drops = !keeps_thinking(&model);
    let n = content.len();
    let cuts = (n.saturating_sub(RESUME_CUTS).max(1)..n)
        .map(|k| {
            let mut cut = map.clone();
            cut.insert("content".into(), Value::Array(content[..k].to_vec()));
            let mut value =
                anthropic_text_blocks("messages", without_cache_markers(&Value::Object(cut)));
            if drops {
                value = without_thinking(value);
            }
            (newest, value)
        })
        .collect();
    (paused, cuts)
}

fn without_thinking(value: Value) -> Value {
    if let Value::Object(map) = &value {
        if role_of(&value) == Some("assistant") {
            if let Some(Value::Array(content)) = map.get("content") {
                let kept: Vec<Value> = content
                    .iter()
                    .filter(|b| {
                        !matches!(
                            py::get(b, "type").and_then(Value::as_str),
                            Some("thinking" | "redacted_thinking")
                        )
                    })
                    .cloned()
                    .collect();
                let mut out = map.clone();
                out.insert("content".into(), Value::Array(kept));
                return Value::Object(out);
            }
        }
    }
    value
}

fn anthropic_text_blocks(role: &str, value: Value) -> Value {
    if role == "system" {
        return text_content(value);
    }
    if let Value::Object(map) = &value {
        if let Some(content) = map.get("content") {
            let mut out = map.clone();
            out.insert("content".into(), text_content(content.clone()));
            return Value::Object(out);
        }
    }
    value
}

fn text_content(content: Value) -> Value {
    match content {
        Value::String(s) => Value::Array(vec![text_block(Value::String(s))]),
        Value::Array(items) => Value::Array(
            items
                .into_iter()
                .map(|b| match &b {
                    Value::Object(m)
                        if m.len() == 2
                            && m.contains_key("type")
                            && m.contains_key("text")
                            && m.get("type") == Some(&Value::String("text".into())) =>
                    {
                        text_block(m["text"].clone())
                    }
                    _ => b,
                })
                .collect(),
        ),
        other => other,
    }
}

fn text_block(text: Value) -> Value {
    let mut m = Map::new();
    m.insert("type".into(), Value::String("text".into()));
    m.insert("text".into(), text);
    Value::Object(m)
}

/// `is_responses_body`: OpenAI Responses bodies carry input / instructions, not messages.
pub fn is_responses_body(body: &Value) -> bool {
    let o = body.as_object();
    o.is_some_and(|o| {
        !o.contains_key("messages") && (o.contains_key("input") || o.contains_key("instructions"))
    })
}

fn extract_blocks_raw(body: &Value, provider: Provider) -> Vec<(String, Value)> {
    if provider != Provider::Anthropic && is_responses_body(body) {
        return extract_responses_blocks(body);
    }
    let mut blocks = Vec::new();
    for tool in py::iter_or_empty(py::get(body, "tools")) {
        blocks.push(("tools".to_string(), tool));
    }
    let mut leading = 0;
    let messages = py::iter_or_empty(py::get(body, "messages"));
    if provider == Provider::Anthropic {
        if py::opt_truthy(py::get(body, "system")) {
            blocks.push(("system".into(), body["system"].clone()));
        }
    } else {
        if let Some(system) = py::present(py::get(body, "system")) {
            blocks.push(("system".into(), system.clone()));
        }
        for m in &messages {
            if !(m.is_object() && role_of(m).is_some_and(|r| SYSTEM_ROLES.contains(&r))) {
                break;
            }
            blocks.push((
                "system".into(),
                py::get(m, "content").cloned().unwrap_or(Value::Null),
            ));
            leading += 1;
        }
    }
    for m in messages.into_iter().skip(leading) {
        let role = if is_tool_result(&m, provider) {
            "tool_results"
        } else {
            "messages"
        };
        blocks.push((role.into(), m));
    }
    blocks
}

pub(crate) fn is_tool_result(m: &Value, provider: Provider) -> bool {
    if py::get(m, "type").and_then(Value::as_str) == Some("function_call_output") {
        return true;
    }
    if provider == Provider::Anthropic {
        let content = py::get(m, "content");
        return role_of(m) == Some("user")
            && content.and_then(Value::as_array).is_some_and(|c| {
                !c.is_empty()
                    && c.iter()
                        .all(|b| py::get(b, "type").and_then(Value::as_str) == Some("tool_result"))
            });
    }
    role_of(m) == Some("tool")
}

fn extract_responses_blocks(body: &Value) -> Vec<(String, Value)> {
    let mut blocks: Vec<(String, Value)> = py::iter_or_empty(py::get(body, "tools"))
        .into_iter()
        .map(|t| ("tools".to_string(), t))
        .collect();
    if let Some(instructions) = py::present(py::get(body, "instructions")) {
        blocks.push(("system".into(), instructions.clone()));
    }
    let mut items: Vec<Value> = match py::get(body, "input") {
        Some(Value::String(s)) => {
            let mut m = Map::new();
            m.insert("role".into(), Value::String("user".into()));
            m.insert("content".into(), Value::String(s.clone()));
            vec![Value::Object(m)]
        }
        other => py::iter_or_empty(other),
    };
    if !py::opt_truthy(py::get(body, "previous_response_id")) {
        while let Some(first) = items.first() {
            let is_message = match py::get(first, "type") {
                None => true,
                Some(t) => t.as_str() == Some("message"),
            };
            if first.is_object()
                && role_of(first).is_some_and(|r| SYSTEM_ROLES.contains(&r))
                && is_message
            {
                let item = items.remove(0);
                blocks.push((
                    "system".into(),
                    py::get(&item, "content").cloned().unwrap_or(Value::Null),
                ));
            } else {
                break;
            }
        }
    }
    for item in items {
        let role = if item.is_object() && is_tool_result(&item, Provider::OpenAi) {
            "tool_results"
        } else {
            "messages"
        };
        blocks.push((role.into(), item));
    }
    blocks
}
