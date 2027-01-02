//! The request's facts beyond its block fingerprints (details.body_facts, usage_facts, waited_on).

use crate::json::Value;

use crate::blocks::Provider;
use crate::fingerprint::{
    cache_markers, digest, rendered_bytes, schema_sets, without_cache_markers,
};
use crate::masks;
use crate::py::{self, dget, int_of, or_empty, PyResult};
use crate::pyjson::{self, Style};

/// What the edge knows about one request beyond its blocks (details.Facts). Field order is the wire order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Facts {
    pub provider: String,
    pub model: String,
    pub prefix_key: Option<String>,
    pub prefix_key_canonical: Option<String>,
    pub prefix_key_masked: Option<String>,
    pub prefix_key_masked_time: Option<String>,
    pub prefix_key_masked_id: Option<String>,
    pub sys_end: i64,
    pub breakpoints: Vec<i64>,
    pub n_pos: i64,
    pub msgs: Vec<String>,
    pub nothink: Vec<String>,
    pub had_thinking: bool,
    pub all_1h: bool,
    pub server_tools: bool,
    pub cache_key: Option<String>,
    pub sent_at: Option<f64>,
    pub done_at: Option<f64>,
    pub write_5m: i64,
    pub write_1h: i64,
    pub cache_write: i64,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    /// What other requests through this edge say about this one (crate::prefixes): seconds since another request
    /// with the same prefix was sent while still waiting for its first byte; since another session's request wrote
    /// the same tools and system prompt (and where its write ended); since another session sent tools and system
    /// that differ from these only in masked values (whether it wrote, and which values: date, id or mixed).
    pub fanout_age: Option<f64>,
    pub shared_age: Option<f64>,
    pub shared_write_pos: Option<i64>,
    pub volatile_shared_age: Option<f64>,
    pub volatile_shared_wrote: bool,
    pub volatile_shared_kind: Option<String>,
    pub session_unprotected: bool,
    pub no_prefix_cache: bool,
    pub continuation: bool,
    pub instructions: bool,
    pub waited_on: Option<String>,
    pub wait_tool: Option<String>,
    /// Anthropic Resumable Messages (#428): the request sends a resumption token with `resumption` before
    /// `messages` in its body, in the order the client wrote it (`Facts.resumption_first`).
    pub resumption_first: bool,
}

pub const WAIT_TOOL_TYPE: &str = "wait_20261101";

/// A tool's name as a label carries it: 1 to 64 of letters, digits, `_`, `.`, `-`.
pub fn plain_label(s: &str) -> bool {
    (1..=64).contains(&s.chars().count())
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
}

fn tool_label(name: Option<&Value>) -> String {
    match name.and_then(Value::as_str) {
        Some(n) if plain_label(n) => format!("tool:{n}"),
        _ => "tool".into(),
    }
}

/// A tool call's id -> its name (Python dict semantics: keys are JSON values, the last write wins).
fn tool_call_names(items: &[Value]) -> Vec<(Value, Value)> {
    let mut names: Vec<(Value, Value)> = Vec::new();
    let mut put = |k: Value, v: Value| {
        if let Some(e) = names.iter_mut().find(|(x, _)| *x == k) {
            e.1 = v;
        } else {
            names.push((k, v));
        }
    };
    for m in items {
        if !m.is_object() {
            continue;
        }
        if matches!(
            py::get(m, "type").and_then(Value::as_str),
            Some("function_call" | "custom_tool_call")
        ) {
            put(
                py::get(m, "call_id").cloned().unwrap_or(Value::Null),
                py::get(m, "name").cloned().unwrap_or(Value::Null),
            );
        }
        for c in py::iter_or_empty(py::get(m, "tool_calls")) {
            if c.is_object() {
                let name = match py::get(&c, "function") {
                    Some(f @ Value::Object(_)) => {
                        py::get(f, "name").cloned().unwrap_or(Value::Null)
                    }
                    _ => Value::Null,
                };
                put(py::get(&c, "id").cloned().unwrap_or(Value::Null), name);
            }
        }
        if py::get(m, "role").and_then(Value::as_str) == Some("assistant") {
            if let Some(Value::Array(content)) = py::get(m, "content") {
                for b in content {
                    if py::get(b, "type").and_then(Value::as_str) == Some("tool_use") {
                        put(
                            py::get(b, "id").cloned().unwrap_or(Value::Null),
                            py::get(b, "name").cloned().unwrap_or(Value::Null),
                        );
                    }
                }
            }
        }
    }
    names
}

fn lookup<'a>(names: &'a [(Value, Value)], key: Option<&Value>) -> Option<&'a Value> {
    let key = key.cloned().unwrap_or(Value::Null);
    names
        .iter()
        .find(|(k, _)| *k == key)
        .map(|(_, v)| v)
        .filter(|v| !v.is_null())
}

/// `waited_on`: what came in since the conversation's previous response.
pub fn waited_on(body: &Value) -> Option<String> {
    if !body.is_object() {
        return None;
    }
    let mut items = py::get(body, "messages");
    if items.is_none_or(Value::is_null) {
        items = py::get(body, "input");
        if let Some(Value::String(s)) = items {
            return if s.is_empty() {
                None
            } else {
                Some("message".into())
            };
        }
    }
    let items = items.and_then(Value::as_array)?;
    let last = items.last().filter(|l| l.is_object())?;
    let names = tool_call_names(items);
    let kind = py::get(last, "type");
    let role = py::get(last, "role").and_then(Value::as_str);
    let kind_str = kind.and_then(Value::as_str);
    if matches!(
        kind_str,
        Some("function_call_output" | "custom_tool_call_output")
    ) {
        return Some(tool_label(lookup(&names, py::get(last, "call_id"))));
    }
    if py::opt_truthy(kind) && kind_str.is_some_and(|k| k.ends_with("_call_output")) {
        return Some("tool".into());
    }
    if role == Some("tool") {
        return Some(tool_label(lookup(&names, py::get(last, "tool_call_id"))));
    }
    if role == Some("function") {
        return Some(tool_label(py::get(last, "name")));
    }
    if role != Some("user") {
        return None;
    }
    let content = py::get(last, "content");
    if let Some(Value::Array(blocks)) = content {
        let results: Vec<&Value> = blocks
            .iter()
            .filter(|b| py::get(b, "type").and_then(Value::as_str) == Some("tool_result"))
            .collect();
        if let Some(last_result) = results.last() {
            return Some(tool_label(lookup(
                &names,
                py::get(last_result, "tool_use_id"),
            )));
        }
    }
    if py::opt_truthy(content) {
        Some("message".into())
    } else {
        None
    }
}

fn answers_wait(messages: Option<&Value>) -> bool {
    let Some(Value::Array(items)) = messages else {
        return false;
    };
    let Some(last) = items.last() else {
        return false;
    };
    if !last.is_object() || py::get(last, "role").and_then(Value::as_str) != Some("user") {
        return false;
    }
    let Some(Value::Array(content)) = py::get(last, "content") else {
        return false;
    };
    let names = tool_call_names(items);
    content.iter().any(|b| {
        py::get(b, "type").and_then(Value::as_str) == Some("tool_result")
            && lookup(&names, py::get(b, "tool_use_id")).and_then(Value::as_str) == Some("wait")
    })
}

fn short_digest(data: &[u8], key: Option<&[u8]>, len: usize) -> String {
    digest(data, key)[..len].to_string()
}

/// `_h`: a 16-character digest of `json.dumps(obj)`.
fn h(obj: &Value, key: Option<&[u8]>) -> String {
    short_digest(pyjson::dumps(obj, Style::DEFAULT).as_bytes(), key, 16)
}

/// `cache_key_digest`.
pub fn cache_key_digest(cache_key: Option<&Value>, key: Option<&[u8]>) -> Option<String> {
    let v = cache_key.filter(|v| py::truthy(v))?;
    Some(short_digest(py::str_of(v).as_bytes(), key, 32))
}

fn s(x: &str) -> Value {
    Value::String(x.to_string())
}

/// `body_facts`: the request-side facts. `rendered`: a message-thread request, whose assistant messages are
/// digested as rendered.
pub fn body_facts(
    provider: Provider,
    body: &Value,
    model: &str,
    credential: &str,
    key: Option<&[u8]>,
    rendered: bool,
) -> Facts {
    let mut f = Facts {
        provider: provider.as_str().into(),
        model: if model.is_empty() {
            py::get(body, "model")
                .filter(|m| py::truthy(m))
                .map(py::str_of)
                .unwrap_or_default()
        } else {
            model.to_string()
        },
        ..Facts::default()
    };
    f.waited_on = waited_on(body);
    if provider == Provider::Anthropic {
        if let (Some(Value::Object(resumption)), Some(keys)) = (
            py::get(body, "resumption"),
            body.as_object().map(|o| o.keys().collect::<Vec<_>>()),
        ) {
            let token = resumption.get("token").is_some_and(py::truthy);
            let at = |name: &str| keys.iter().position(|k| k.as_str() == name);
            if let (true, Some(r), Some(m)) = (token, at("resumption"), at("messages")) {
                f.resumption_first = r < m;
            }
        }
    }
    let tools_value = py::get(body, "tools")
        .filter(|t| py::truthy(t))
        .cloned()
        .unwrap_or(Value::Array(vec![]));
    let tools = py::iter(Some(&tools_value));
    if tools
        .iter()
        .any(|t| py::get(t, "type").and_then(Value::as_str) == Some(WAIT_TOOL_TYPE))
    {
        f.wait_tool = Some(
            if answers_wait(py::get(body, "messages")) {
                "answered"
            } else {
                "declared"
            }
            .into(),
        );
    }
    f.server_tools = tools.iter().any(|t| {
        t.is_object()
            && py::opt_truthy(py::get(t, "type"))
            && py::get(t, "type").and_then(Value::as_str) != Some("custom")
            && py::get(t, "input_schema").is_none()
    });
    let items: Vec<Value> = match py::present(py::get(body, "messages")) {
        Some(m) => py::iter(Some(m)),
        None => match py::get(body, "input") {
            Some(Value::Array(a)) => a.clone(),
            _ => Vec::new(),
        },
    };
    let obj = body.as_object();
    let mut system: Value = match obj.and_then(|o| o.get("system")) {
        Some(v) => v.clone(),
        None => py::get(body, "instructions")
            .cloned()
            .unwrap_or(Value::Null),
    };
    if system.is_null() {
        system = items
            .iter()
            .find(|m| {
                m.is_object()
                    && matches!(
                        py::get(m, "role").and_then(Value::as_str),
                        Some("system" | "developer")
                    )
            })
            .map(|m| py::get(m, "content").cloned().unwrap_or(Value::Null))
            .unwrap_or(Value::Null);
    }
    f.instructions = obj.is_some_and(|o| !o.contains_key("messages"))
        && py::present(py::get(body, "instructions")).is_some();
    let mut credential = credential.to_string();
    if let Some(salt) = py::get(body, "cache_salt").filter(|v| py::truthy(v)) {
        credential = format!(
            "{credential}:{}",
            short_digest(py::str_of(salt).as_bytes(), key, 12)
        );
    }
    if py::truthy(&tools_value) || py::truthy(&system) {
        let head = vec![s(provider.as_str()), s(&f.model), s(&credential)];
        let mut all = head.clone();
        all.push(without_cache_markers(&tools_value));
        all.push(without_cache_markers(&system));
        f.prefix_key = Some(h(&Value::Array(all), key));
        let tools_c = pyjson::dumps(
            &schema_sets(&without_cache_markers(&tools_value)),
            Style::SORTED,
        );
        let system_c = pyjson::dumps(&without_cache_markers(&system), Style::SORTED);
        let mut head = head;
        head.push(Value::String(tools_c));
        let with = |text: String| {
            let mut v = head.clone();
            v.push(Value::String(text));
            h(&Value::Array(v), key)
        };
        f.prefix_key_canonical = Some(with(system_c.clone()));
        f.prefix_key_masked = Some(with(masks::mask_volatiles_json(&system_c)));
        f.prefix_key_masked_time = Some(with(masks::mask_only_json(&system_c, &["date", "time"])));
        f.prefix_key_masked_id = Some(with(masks::mask_only_json(&system_c, &["id"])));
    }
    f.cache_key = cache_key_digest(py::get(body, "prompt_cache_key"), key);
    let mut controls = Vec::new();
    cache_markers(body, &mut controls);
    f.all_1h = !controls.is_empty() && controls.iter().all(|c| c.get("ttl") == Some(&s("1h")));

    let mut pos: i64 = 0;
    for t in &tools {
        if t.as_object()
            .is_some_and(|o| o.contains_key("cache_control"))
        {
            f.breakpoints.push(pos);
        }
        pos += 1;
    }
    if provider == Provider::Anthropic {
        let sys_blocks: Vec<Value> = match &system {
            Value::Array(a) => a.clone(),
            v if py::truthy(v) => vec![v.clone()],
            _ => Vec::new(),
        };
        for b in &sys_blocks {
            if b.as_object()
                .is_some_and(|o| o.contains_key("cache_control"))
            {
                f.breakpoints.push(pos);
            }
            pos += 1;
        }
    }
    f.sys_end = pos;
    let mut last_type: Option<Value> = None;
    for m in &items {
        if !m.is_object() {
            continue;
        }
        let content = py::get(m, "content");
        let blocks: Vec<Value> = match content {
            Some(Value::Array(a)) => a.clone(),
            None | Some(Value::Null) => Vec::new(),
            Some(Value::String(x)) if x.is_empty() => Vec::new(),
            Some(v) => vec![v.clone()],
        };
        let mut kept = Vec::new();
        for b in &blocks {
            let btype = if b.is_object() {
                py::get(b, "type").cloned().unwrap_or(Value::Null)
            } else {
                s("text")
            };
            let bt = btype.as_str();
            if matches!(bt, Some("thinking" | "redacted_thinking")) {
                f.had_thinking = true;
            } else {
                kept.push(without_cache_markers(b));
            }
            let collapse = matches!(bt, Some("tool_use" | "tool_result"));
            if !(collapse && last_type.as_ref() == Some(&btype)) {
                pos += 1;
            }
            last_type = Some(btype);
            if b.as_object()
                .is_some_and(|o| o.contains_key("cache_control"))
            {
                f.breakpoints.push(pos - 1);
            }
        }
        let role = py::get(m, "role").cloned().unwrap_or(Value::Null);
        let mtype = py::get(m, "type").cloned().unwrap_or(Value::Null);
        let nothink = Value::Array(vec![role.clone(), mtype, Value::Array(kept)]);
        if rendered && role.as_str() == Some("assistant") {
            f.msgs.push(short_digest(
                rendered_bytes(&without_cache_markers(m)).as_bytes(),
                key,
                16,
            ));
            f.nothink
                .push(short_digest(rendered_bytes(&nothink).as_bytes(), key, 16));
        } else {
            f.msgs.push(h(&without_cache_markers(m), key));
            f.nothink.push(h(&nothink, key));
        }
    }
    f.n_pos = pos;
    if py::opt_truthy(py::get(body, "cache_control")) && pos != 0 {
        f.breakpoints.push(pos - 1);
    }
    f
}

// The usage readers below are pricing.py's, read as Python reads them: a value Python's `int()` refuses, or a
// `.get` on something that is not an object, is an error (PyError), and the turn is then recorded as
// `not_recorded`, as the Python edge records it.

fn has(usage: &Value, key: &str) -> bool {
    usage.as_object().is_some_and(|o| o.contains_key(key))
}

fn responses_usage(usage: &Value) -> bool {
    !has(usage, "prompt_tokens") && has(usage, "input_tokens")
}

/// (prompt tokens, cached tokens) from the provider's usage (pricing.normalize_usage).
pub fn normalize_usage(provider: Provider, usage: &Value) -> PyResult<(i64, i64)> {
    if provider == Provider::Anthropic {
        let read = int_of(dget(usage, "cache_read_input_tokens")?)?;
        let write = int_of(dget(usage, "cache_creation_input_tokens")?)?;
        return Ok((int_of(dget(usage, "input_tokens")?)? + read + write, read));
    }
    if responses_usage(usage) {
        let details = or_empty(dget(usage, "input_tokens_details")?);
        return Ok((
            int_of(dget(usage, "input_tokens")?)?,
            int_of(dget(&details, "cached_tokens")?)?,
        ));
    }
    let details = or_empty(dget(usage, "prompt_tokens_details")?);
    Ok((chat_prompt(usage)?, chat_cached(usage, &details)?))
}

fn vendor_cached(usage: &Value) -> Option<i64> {
    match py::get(usage, "prompt_cache_hit_tokens") {
        Some(Value::Number(n)) if !pyjson::is_float(n) => n.as_i64(),
        _ => None,
    }
}

fn chat_prompt(usage: &Value) -> PyResult<i64> {
    let mut prompt = int_of(dget(usage, "prompt_tokens")?)?;
    if prompt == 0 {
        if let Some(hit) = vendor_cached(usage) {
            prompt = hit + int_of(dget(usage, "prompt_cache_miss_tokens")?)?;
        }
    }
    Ok(prompt)
}

fn chat_cached(usage: &Value, details: &Value) -> PyResult<i64> {
    // int(details.get("cached_tokens", 0) or usage.get("cached_tokens", 0) or 0): the first truthy of the two
    let first = dget(details, "cached_tokens")?
        .filter(|v| py::truthy(v))
        .or(dget(usage, "cached_tokens")?);
    let mut cached = int_of(first)?;
    if cached == 0 {
        if let Some(hit) = vendor_cached(usage) {
            cached = hit;
        }
    }
    Ok(cached)
}

/// Every prompt token written to the cache (pricing.breakdown(...).writes).
pub fn cache_writes(provider: Provider, usage: &Value) -> PyResult<i64> {
    if provider == Provider::Anthropic {
        int_of(dget(usage, "cache_read_input_tokens")?)?;
        let total = int_of(dget(usage, "cache_creation_input_tokens")?)?;
        let split = or_empty(dget(usage, "cache_creation")?);
        let w1h = int_of(dget(&split, "ephemeral_1h_input_tokens")?)?;
        let w5m = if py::truthy(&split) {
            int_of(dget(&split, "ephemeral_5m_input_tokens")?)?
        } else {
            total - w1h
        };
        int_of(dget(usage, "input_tokens")?)?;
        int_of(dget(usage, "output_tokens")?)?;
        return Ok(w5m + w1h);
    }
    let details = if responses_usage(usage) {
        int_of(dget(usage, "input_tokens")?)?;
        int_of(dget(usage, "output_tokens")?)?;
        or_empty(dget(usage, "input_tokens_details")?)
    } else {
        chat_prompt(usage)?;
        int_of(dget(usage, "completion_tokens")?)?;
        or_empty(dget(usage, "prompt_tokens_details")?)
    };
    chat_cached(usage, &details)?;
    let write = int_of(dget(&details, "cache_write_tokens")?)?;
    // (_ttl_12h splits the writes and never raises; the sum is the same)
    Ok(write)
}

pub fn completion_tokens(provider: Provider, usage: &Value) -> PyResult<i64> {
    if provider == Provider::Anthropic
        || (!has(usage, "completion_tokens") && has(usage, "output_tokens"))
    {
        return int_of(dget(usage, "output_tokens")?);
    }
    int_of(dget(usage, "completion_tokens")?)
}

/// `usage_facts`.
pub fn usage_facts(
    f: &mut Facts,
    provider: Provider,
    usage: &Value,
    cache_write: i64,
) -> PyResult<()> {
    let created = or_empty(dget(usage, "cache_creation")?);
    let write_5m = int_of(dget(&created, "ephemeral_5m_input_tokens")?)?;
    let write_1h = int_of(dget(&created, "ephemeral_1h_input_tokens")?)?;
    let prompt_tokens = normalize_usage(provider, usage)?.0;
    let completion_tokens = completion_tokens(provider, usage)?;
    f.write_5m = write_5m;
    f.write_1h = write_1h;
    f.cache_write = cache_write;
    f.prompt_tokens = prompt_tokens;
    f.completion_tokens = completion_tokens;
    if provider == Provider::Anthropic && !py::truthy(&created) && f.cache_write != 0 {
        f.write_5m = f.cache_write;
    }
    Ok(())
}
