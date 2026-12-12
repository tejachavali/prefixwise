//! A streamed answer, read as it passes (proxy.StreamAccumulator, for Anthropic Messages and OpenAI Chat
//! Completions and Responses): the parts of a non-streamed payload a record needs (id, model, usage, the
//! provider's diagnostics), and whether the answer arrived whole.
//!
//! A stream that ends before the model finished is a failure (`upstream_dropped`), and one that ends with an error
//! event is a failure named by it: partial usage is never recorded as a turn. OpenAI Chat Completions send usage
//! only with `stream_options.include_usage`; without it a whole stream is a turn with no usage (verdict unknown).

use serde_json::{Map, Value};

use crate::blocks::{Api, Provider};
use crate::edge::Response;
use crate::py;

/// Feed it the stream's bytes as they pass; `finish` gives the [`Response`] to record.
#[derive(Debug)]
pub struct StreamReader {
    provider: Provider,
    api: Api,
    line: Vec<u8>,
    payload: Map<String, Value>,
    done: bool,
    finished: bool,
    error: Option<String>,
}

fn cut(s: String) -> String {
    s.chars().take(80).collect()
}

impl StreamReader {
    pub fn new(provider: Provider, api: Api) -> StreamReader {
        let mut payload = Map::new();
        payload.insert("usage".into(), Value::Object(Map::new()));
        StreamReader {
            provider,
            api,
            line: Vec::new(),
            payload,
            done: false,
            finished: false,
            error: None,
        }
    }

    /// The client received the whole answer.
    pub fn complete(&self) -> bool {
        self.done || self.finished
    }

    /// Some bytes of the stream, in order (any split: lines are put back together).
    pub fn feed(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.line.push(b);
            if b == b'\n' {
                let line = std::mem::take(&mut self.line);
                self.feed_line(&line);
            }
        }
    }

    fn feed_line(&mut self, line: &[u8]) {
        let Some(data) = line.strip_prefix(b"data:") else {
            return;
        };
        let data = data.trim_ascii();
        if data == b"[DONE]" {
            self.done = true;
            return;
        }
        if data.is_empty() {
            return;
        }
        let Ok(event) = serde_json::from_slice::<Value>(data) else {
            return;
        };
        if !event.is_object() {
            return;
        }
        match (self.provider, self.api) {
            (Provider::Anthropic, _) => self.anthropic(&event),
            (Provider::OpenAi, Api::Responses) => self.responses(&event),
            (Provider::OpenAi, Api::Chat) => self.chat(&event),
        }
    }

    fn set(&mut self, key: &str, v: &Value) {
        self.payload.insert(key.into(), v.clone());
    }

    fn chat(&mut self, event: &Value) {
        for k in ["id", "model"] {
            if let Some(v) = py::get(event, k).filter(|v| py::truthy(v)) {
                if !self.payload.contains_key(k) {
                    self.set(k, v);
                }
            }
        }
        for k in ["prompt_cache_diagnostics", "diagnostics"] {
            if let Some(v) = py::get(event, k).filter(|v| v.is_object()) {
                self.set(k, v);
            }
        }
        let choices: Vec<Value> = py::get(event, "choices")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let reasons: Vec<&Value> = choices
            .iter()
            .filter_map(|c| py::get(c, "finish_reason"))
            .filter(|r| py::truthy(r))
            .collect();
        let err = py::get(event, "error").filter(|e| e.is_object());
        if err.is_some_and(py::truthy) || reasons.iter().any(|r| r.as_str() == Some("error")) {
            let e = err.cloned().unwrap_or(Value::Null);
            let kind = py::get(&e, "type")
                .filter(|v| py::truthy(v))
                .or_else(|| py::get(&e, "code").filter(|v| py::truthy(v)))
                .map(py::str_of)
                .unwrap_or_else(|| "upstream_error".into());
            self.error = Some(cut(kind));
        } else if !reasons.is_empty() {
            self.finished = true;
        }
        if let Some(u) = py::get(event, "usage").filter(|u| u.is_object()) {
            self.set("usage", u);
            if choices.is_empty() {
                self.finished = true;
            }
        }
    }

    fn responses(&mut self, event: &Value) {
        let kind = py::get(event, "type").and_then(Value::as_str);
        if matches!(
            kind,
            Some("response.completed" | "response.incomplete" | "response.failed")
        ) {
            self.done = true;
        }
        if matches!(kind, Some("response.failed" | "error")) {
            let failed = py::get(event, "response")
                .filter(|r| r.is_object())
                .unwrap_or(event);
            let err = py::get(failed, "error")
                .filter(|e| e.is_object())
                .unwrap_or(failed);
            let t = py::get(err, "type").filter(|t| !t.is_null());
            let named = t.filter(|t| !matches!(t.as_str(), Some("error" | "response.failed")));
            let kind = match named {
                Some(t) => py::str_of(t),
                None => py::get(err, "code")
                    .filter(|c| py::truthy(c))
                    .map(py::str_of)
                    .unwrap_or_else(|| "upstream_error".into()),
            };
            self.error = Some(cut(kind));
        }
        let Some(resp) = py::get(event, "response")
            .filter(|r| r.is_object())
            .cloned()
        else {
            return;
        };
        for k in ["id", "model"] {
            if let Some(v) = py::get(&resp, k).filter(|v| py::truthy(v)) {
                self.set(k, v);
            }
        }
        if let Some(d) = py::get(&resp, "prompt_cache_diagnostics").filter(|d| d.is_object()) {
            self.set("prompt_cache_diagnostics", d);
        }
        if let Some(u) = py::get(&resp, "usage").filter(|u| u.is_object()) {
            self.set("usage", u);
        }
    }

    fn anthropic(&mut self, event: &Value) {
        let kind = py::get(event, "type").and_then(Value::as_str);
        match kind {
            Some("message_stop") => self.done = true,
            Some("error") => {
                let err = py::get(event, "error")
                    .filter(|e| e.is_object())
                    .cloned()
                    .unwrap_or(Value::Null);
                let t = py::get(&err, "type")
                    .filter(|t| py::truthy(t))
                    .map(py::str_of);
                self.error = Some(cut(t.unwrap_or_else(|| "upstream_error".into())));
            }
            Some("message_start") => {
                let msg = py::get(event, "message")
                    .filter(|m| m.is_object())
                    .cloned()
                    .unwrap_or(Value::Null);
                for k in ["id", "model"] {
                    if let Some(v) = py::get(&msg, k).filter(|v| py::truthy(v)) {
                        self.set(k, v);
                    }
                }
                for k in ["prompt_cache_diagnostics", "diagnostics"] {
                    if let Some(v) = py::get(&msg, k).filter(|v| v.is_object()) {
                        self.set(k, v);
                    }
                }
                if let Some(Value::Object(u)) = py::get(&msg, "usage") {
                    if let Some(Value::Object(usage)) = self.payload.get_mut("usage") {
                        for (k, v) in u {
                            usage.insert(k.clone(), v.clone());
                        }
                    }
                }
            }
            Some("message_delta") => {
                if py::get(event, "delta")
                    .and_then(|d| py::get(d, "stop_reason"))
                    .is_some_and(py::truthy)
                {
                    self.finished = true;
                }
                if let Some(Value::Object(u)) = py::get(event, "usage") {
                    if let Some(Value::Object(usage)) = self.payload.get_mut("usage") {
                        // message_delta usage is cumulative; only non-null values overwrite.
                        for (k, v) in u.iter().filter(|(_, v)| !v.is_null()) {
                            usage.insert(k.clone(), v.clone());
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// The answer as a [`Response`]: its payload, or a failure (`upstream_dropped`, an error event's type).
    pub fn finish(mut self, status: u16) -> Response {
        if !self.line.is_empty() {
            let line = std::mem::take(&mut self.line);
            self.feed_line(&line);
        }
        let error = if let Some(e) = self.error.take() {
            Some(e)
        } else if !self.complete() {
            Some("upstream_dropped".into())
        } else {
            None
        };
        Response {
            status,
            payload: Value::Object(self.payload),
            error,
        }
    }
}
