//! What Python makes of a JSON value: truthiness, `str()`, `int()`, iteration. The edge's rules are written in
//! Python's terms (`body.get("system") or []`, `str(body.get("model"))`), so they are read the same way here.

use serde_json::Value;

use crate::pyjson;

/// Python's `bool(v)`.
pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => {
            if pyjson::is_float(n) {
                n.to_string()
                    .parse::<f64>()
                    .map(|x| x != 0.0)
                    .unwrap_or(true)
            } else {
                !n.to_string()
                    .trim_start_matches('-')
                    .trim_start_matches('0')
                    .is_empty()
            }
        }
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

pub fn opt_truthy(v: Option<&Value>) -> bool {
    v.is_some_and(truthy)
}

/// `d.get(key)` that is not None (Python's `is not None`).
pub fn present(v: Option<&Value>) -> Option<&Value> {
    v.filter(|x| !x.is_null())
}

/// Python's `str(v)` for a value read from JSON.
pub fn str_of(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => repr(other),
    }
}

/// Python's `repr(v)`.
pub fn repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(_) => pyjson::dumps(v, pyjson::Style::RAW),
        Value::String(s) => repr_str(s),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(repr).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", repr_str(k), repr(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::new();
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python's `int(v or 0)` for a token count. A value Python's `int()` would refuse (text that is not a number,
/// a list) counts as 0 here: usage is the provider's, and such a usage is not one any provider sends.
pub fn int_or_zero(v: Option<&Value>) -> i64 {
    match v {
        Some(Value::Number(n)) => {
            if let Some(i) = n.as_i64() {
                i
            } else {
                n.to_string()
                    .parse::<f64>()
                    .map(|x| x.trunc() as i64)
                    .unwrap_or(0)
            }
        }
        Some(Value::Bool(b)) => *b as i64,
        Some(Value::String(s)) => s.trim().parse::<i64>().unwrap_or(0),
        _ => 0,
    }
}

/// `for x in v`: a list's items, a dict's keys, a string's characters; nothing for anything else (Python would
/// raise on a number; the edge then records nothing it could not read).
pub fn iter(v: Option<&Value>) -> Vec<Value> {
    match v {
        Some(Value::Array(a)) => a.clone(),
        Some(Value::Object(o)) => o.keys().map(|k| Value::String(k.clone())).collect(),
        Some(Value::String(s)) => s.chars().map(|c| Value::String(c.to_string())).collect(),
        _ => Vec::new(),
    }
}

/// `v or []`, iterated.
pub fn iter_or_empty(v: Option<&Value>) -> Vec<Value> {
    if opt_truthy(v) {
        iter(v)
    } else {
        Vec::new()
    }
}

pub fn get<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    v.as_object().and_then(|o| o.get(key))
}
