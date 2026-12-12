//! What Python makes of a JSON value: truthiness, `str()`, `int()`, iteration. The edge's rules are written in
//! Python's terms (`body.get("system") or []`, `str(body.get("model"))`), so they are read the same way here.

use crate::json::Value;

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

/// What Python raises on a value it cannot read (an `int()` of text that is not a number, `.get` on a list): the
/// Python edge then records the turn as `not_recorded`, and so does this one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PyError;

pub type PyResult<T> = Result<T, PyError>;

/// `d.get(key)`, where `d` must be a dict.
pub fn dget<'a>(d: &'a Value, key: &str) -> PyResult<Option<&'a Value>> {
    match d {
        Value::Object(o) => Ok(o.get(key)),
        _ => Err(PyError),
    }
}

/// `x or {}`: the value when it is truthy, else an empty dict.
pub fn or_empty(v: Option<&Value>) -> Value {
    v.filter(|x| truthy(x))
        .cloned()
        .unwrap_or_else(|| Value::Object(Default::default()))
}

/// Python's `int(v or 0)`. A count beyond 64 bits is held at the largest one (Python keeps every digit).
pub fn int_of(v: Option<&Value>) -> PyResult<i64> {
    let Some(v) = v.filter(|x| truthy(x)) else {
        return Ok(0);
    };
    match v {
        Value::Bool(b) => Ok(*b as i64),
        Value::Number(n) if !pyjson::is_float(n) => {
            Ok(n.as_i64().unwrap_or(if n.to_string().starts_with('-') {
                i64::MIN
            } else {
                i64::MAX
            }))
        }
        Value::Number(n) => {
            let x: f64 = n.to_string().parse().map_err(|_| PyError)?;
            if x.is_finite() {
                Ok(x.trunc() as i64)
            } else {
                Err(PyError) // int(inf): OverflowError; int(nan): ValueError
            }
        }
        Value::String(s) => int_str(s).ok_or(PyError),
        _ => Err(PyError),
    }
}

/// Python's `int(text)`: whitespace around it, a sign, decimal digits of any script, single `_` between digits.
fn int_str(s: &str) -> Option<i64> {
    let digits = number_text(s, false)?;
    digits.parse::<i64>().ok().or_else(|| {
        let neg = digits.starts_with('-');
        digits
            .trim_start_matches(['-', '+'])
            .bytes()
            .all(|b| b.is_ascii_digit())
            .then_some(if neg { i64::MIN } else { i64::MAX })
    })
}

/// Python's `float(text)` (the `x-prefixwise-cache-ttl` header): as `int()`, plus a fraction, an exponent,
/// `inf` and `nan`. None for anything else.
pub fn float_str(s: &str) -> Option<f64> {
    let t = s.trim_matches(|c: char| c.is_whitespace());
    let lower = t.to_ascii_lowercase();
    let word = lower.trim_start_matches(['-', '+']);
    if matches!(word, "inf" | "infinity" | "nan") {
        return lower.parse::<f64>().ok().or(Some(if word == "nan" {
            f64::NAN
        } else if lower.starts_with('-') {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        }));
    }
    number_text(s, true)?.parse::<f64>().ok()
}

/// The text with its digits in ASCII and its `_` separators gone, when it is a number as Python's `int()` (or,
/// with `float`, `float()`) reads one; None otherwise.
fn number_text(s: &str, float: bool) -> Option<String> {
    let t = s.trim_matches(|c: char| c.is_whitespace());
    let mut out = String::with_capacity(t.len());
    let mut prev_digit = false;
    let chars: Vec<char> = t.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if let Some(d) = digit_value(c) {
            out.push(char::from(b'0' + d));
            prev_digit = true;
            continue;
        }
        let next_digit = chars.get(i + 1).is_some_and(|n| digit_value(*n).is_some());
        match c {
            '_' if prev_digit && next_digit => {}
            '+' | '-' if i == 0 || (float && matches!(chars[i - 1], 'e' | 'E')) => out.push(c),
            '.' | 'e' | 'E' if float => out.push(c),
            _ => return None,
        }
        prev_digit = false;
    }
    out.bytes().any(|b| b.is_ascii_digit()).then_some(out)
}

/// A decimal digit's value, in any script (Unicode's decimal digits come in runs of ten, from 0).
fn digit_value(c: char) -> Option<u8> {
    if c.is_ascii_digit() {
        return Some(c as u8 - b'0');
    }
    if c.is_ascii() || !crate::masks::is_decimal(c) {
        return None;
    }
    let mut start = c as u32;
    while start > 0 && char::from_u32(start - 1).is_some_and(crate::masks::is_decimal) {
        start -= 1;
    }
    Some(((c as u32 - start) % 10) as u8)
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
