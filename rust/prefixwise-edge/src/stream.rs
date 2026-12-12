//! A streamed answer, read as it passes (proxy.StreamAccumulator, for Anthropic Messages and OpenAI Chat
//! Completions and Responses): the parts of a non-streamed payload a record needs (id, model, usage, the
//! provider's diagnostics), and whether the answer arrived whole.
//!
//! A stream that ends before the model finished is a failure (`upstream_dropped`), and one that ends with an error
//! event is a failure named by it: partial usage is never recorded as a turn. OpenAI Chat Completions send usage
//! only with `stream_options.include_usage`; without it a whole stream is a turn with no usage (verdict unknown).

use crate::json::{Map, Value};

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
    /// An event Python's json reads and serde_json does not (NaN, a lone surrogate, nesting past 128): its fields
    /// are lost here, so the turn is `not_recorded` rather than a success with part of its usage.
    unreadable: bool,
}

/// An error label as the Python edge keeps it: `str(kind)[:80]`.
fn label80(s: String) -> String {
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
            unreadable: false,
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
        // bytes.strip(): space, \t, \n, \r, \x0b, \x0c
        let ws = |b: &u8| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c);
        let start = data.iter().position(|b| !ws(b)).unwrap_or(data.len());
        let end = data.iter().rposition(|b| !ws(b)).map_or(start, |i| i + 1);
        let data = &data[start..end];
        if data == b"[DONE]" {
            self.done = true;
            return;
        }
        if data.is_empty() {
            return;
        }
        let event = match crate::json::from_slice(data) {
            Ok(event) => event,
            Err(e) => {
                // Text that is not JSON is skipped, as Python skips it; JSON only Python reads is not (the
                // turn is then `not_recorded`, as the Python edge records what it cannot read).
                self.unreadable |= e.python_reads;
                return;
            }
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

    /// The source's `id` and `model` when set (`only_first`: kept from the first event that has them), and its
    /// diagnostics objects.
    fn take_ids(&mut self, src: &Value, only_first: bool, diagnostics: &[&str]) {
        for k in ["id", "model"] {
            if let Some(v) = py::get(src, k).filter(|v| py::truthy(v)) {
                if !(only_first && self.payload.contains_key(k)) {
                    self.set(k, v);
                }
            }
        }
        for k in diagnostics {
            if let Some(v) = py::get(src, k).filter(|v| v.is_object()) {
                self.set(k, v);
            }
        }
    }

    fn chat(&mut self, event: &Value) {
        self.take_ids(event, true, &["prompt_cache_diagnostics", "diagnostics"]);
        let choices: &[Value] = py::get(event, "choices")
            .and_then(Value::as_array)
            .map_or(&[], Vec::as_slice);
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
            self.error = Some(label80(kind));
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
            self.error = Some(label80(kind));
        }
        let Some(resp) = py::get(event, "response")
            .filter(|r| r.is_object())
            .cloned()
        else {
            return;
        };
        self.take_ids(&resp, false, &["prompt_cache_diagnostics"]);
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
                self.error = Some(label80(t.unwrap_or_else(|| "upstream_error".into())));
            }
            Some("message_start") => {
                let msg = py::get(event, "message")
                    .filter(|m| m.is_object())
                    .cloned()
                    .unwrap_or(Value::Null);
                self.take_ids(&msg, false, &["prompt_cache_diagnostics", "diagnostics"]);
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
        } else if self.unreadable {
            Some("not_recorded".into())
        } else {
            None
        };
        Response {
            status,
            payload: Value::Object(self.payload).into(),
            error,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn anthropic_stream(extra: &str) -> Response {
        let events = [
            r#"{"type":"message_start","message":{"id":"msg_1","model":"m","usage":{"input_tokens":5,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":1}}}"#,
            extra,
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}"#,
            r#"{"type":"message_stop"}"#,
        ];
        let mut r = StreamReader::new(Provider::Anthropic, Api::Chat);
        for e in events.iter().filter(|e| !e.is_empty()) {
            r.feed(format!("data: {e}\n\n").as_bytes());
        }
        r.finish(200)
    }

    #[test]
    fn an_event_only_python_reads_makes_the_turn_unrecorded() {
        assert_eq!(anthropic_stream("").error, None);
        // NaN, Infinity and deep nesting are JSON to Python's json.loads; this crate cannot hold them
        for event in [
            r#"{"type":"ping","x":NaN}"#.to_string(),
            r#"{"type":"ping","x":-Infinity}"#.to_string(),
            format!(
                r#"{{"type":"ping","x":{}{}}}"#,
                "[".repeat(200),
                "]".repeat(200)
            ),
        ] {
            assert_eq!(
                anthropic_stream(&event).error.as_deref(),
                Some("not_recorded"),
                "{event:.60}"
            );
        }
        // text that is not JSON at all is skipped, as Python skips it
        assert_eq!(anthropic_stream("keep-alive").error, None);
    }
}
