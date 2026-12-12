//! JSON text exactly as Python's `json.dumps` writes it.
//!
//! Every hash the edge makes is over JSON text that the Python edge wrote with `json.dumps`, so this writer has to
//! match it byte for byte: key order (insertion order, or sorted by code point), separators (`", "` and `": "` by
//! default, `","` and `":"` compact), `ensure_ascii` (every character outside printable ASCII as `\uXXXX`, a
//! character beyond the BMP as a surrogate pair), and numbers as Python reads and writes them: an integer literal
//! stays an integer (`-0` is `0`), any literal with a fraction or an exponent is a float written as Python's
//! `repr` writes it (`1e+16`, `1e-05`, `100.0`, `Infinity`).
//!
//! Values are `serde_json::Value`s parsed with `preserve_order` (a JSON object keeps its keys in the order sent, as
//! a Python dict does) and `arbitrary_precision` (a number keeps the literal it was written with, so it can be
//! read as Python would read it).

use serde_json::{Number, Value};

/// How `json.dumps` was called.
#[derive(Clone, Copy, Debug)]
pub struct Style {
    pub sort_keys: bool,
    pub ensure_ascii: bool,
    /// `separators=(",", ":")` when true; Python's default `(", ", ": ")` when false.
    pub compact: bool,
}

impl Style {
    /// `json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`: canonical bytes before NFC.
    pub const CANONICAL: Style = Style {
        sort_keys: true,
        ensure_ascii: false,
        compact: true,
    };
    /// `json.dumps(v, ensure_ascii=False)`: raw bytes as sent.
    pub const RAW: Style = Style {
        sort_keys: false,
        ensure_ascii: false,
        compact: false,
    };
    /// `json.dumps(v)`: the wire form, and the per-message digests.
    pub const DEFAULT: Style = Style {
        sort_keys: false,
        ensure_ascii: true,
        compact: false,
    };
    /// `json.dumps(v, sort_keys=True, separators=(",", ":"))`: request parameters.
    pub const SORTED_COMPACT_ASCII: Style = Style {
        sort_keys: true,
        ensure_ascii: true,
        compact: true,
    };
    /// `json.dumps(v, sort_keys=True)`.
    pub const SORTED: Style = Style {
        sort_keys: true,
        ensure_ascii: true,
        compact: false,
    };
    /// `json.dumps(v, separators=(",", ":"), ensure_ascii=False)`.
    pub const COMPACT: Style = Style {
        sort_keys: false,
        ensure_ascii: false,
        compact: true,
    };
}

pub fn dumps(value: &Value, style: Style) -> String {
    let mut out = String::new();
    write_value(&mut out, value, style);
    out
}

fn write_value(out: &mut String, value: &Value, style: Style) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => write_number(out, n),
        Value::String(s) => write_str(out, s, style.ensure_ascii),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(if style.compact { "," } else { ", " });
                }
                write_value(out, item, style);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            if style.sort_keys {
                // Python compares str by code point; Rust's String order (UTF-8 bytes) is the same order.
                entries.sort_by(|a, b| a.0.cmp(b.0));
            }
            for (i, (k, v)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(if style.compact { "," } else { ", " });
                }
                write_str(out, k, style.ensure_ascii);
                out.push_str(if style.compact { ":" } else { ": " });
                write_value(out, v, style);
            }
            out.push('}');
        }
    }
}

/// A JSON string as Python escapes it.
pub fn write_str(out: &mut String, s: &str, ensure_ascii: bool) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => push_u(out, c as u32),
            c if ensure_ascii && !(' '..='~').contains(&c) => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    push_u(out, *unit as u32);
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_u(out: &mut String, unit: u32) {
    out.push_str(&format!("\\u{unit:04x}"));
}

/// Is this number one Python reads as a float (its literal has a fraction or an exponent)?
pub fn is_float(n: &Number) -> bool {
    let s = n.to_string();
    s.contains(['.', 'e', 'E'])
}

fn write_number(out: &mut String, n: &Number) {
    let literal = n.to_string();
    if literal.contains(['.', 'e', 'E']) {
        out.push_str(&float_repr(literal.parse::<f64>().unwrap_or(f64::NAN)));
    } else {
        // An integer: Python's int keeps every digit; `-0` is 0.
        let (neg, digits) = match literal.strip_prefix('-') {
            Some(d) => (true, d),
            None => (false, literal.as_str()),
        };
        let digits = digits.trim_start_matches('0');
        if digits.is_empty() {
            out.push('0');
        } else {
            if neg {
                out.push('-');
            }
            out.push_str(digits);
        }
    }
}

/// A float as Python's `repr` (and so `json.dumps`) writes it: the shortest digits that read back as the same
/// float, positional from 1e-4 up to 1e16, scientific outside that (`1e-05`, `1.5e+16`), `.0` on a whole number.
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 {
            "Infinity".into()
        } else {
            "-Infinity".into()
        };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0.0".into()
        } else {
            "0.0".into()
        };
    }
    // Rust's `{:e}` gives the shortest round-trip digits too: "1.5e300", "-1e-5".
    let sci = format!("{:e}", x);
    let (mantissa, exp) = sci.split_once('e').expect("{:e} has an exponent");
    let exp: i32 = exp.parse().expect("exponent");
    let (neg, mantissa) = match mantissa.strip_prefix('-') {
        Some(m) => (true, m),
        None => (false, mantissa),
    };
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let decpt = exp + 1; // the decimal point's position after the first digit
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if (-3..=16).contains(&decpt) {
        if decpt <= 0 {
            out.push_str("0.");
            out.push_str(&"0".repeat((-decpt) as usize));
            out.push_str(&digits);
        } else if decpt as usize >= digits.len() {
            out.push_str(&digits);
            out.push_str(&"0".repeat(decpt as usize - digits.len()));
            out.push_str(".0");
        } else {
            out.push_str(&digits[..decpt as usize]);
            out.push('.');
            out.push_str(&digits[decpt as usize..]);
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let e = decpt - 1;
        out.push('e');
        out.push(if e < 0 { '-' } else { '+' });
        out.push_str(&format!("{:02}", e.abs()));
    }
    out
}

/// A float as a JSON number value (`serde_json` with `arbitrary_precision` keeps the literal).
pub fn float_value(x: f64) -> Value {
    Value::Number(
        float_repr(x)
            .parse::<Number>()
            .unwrap_or_else(|_| Number::from(0)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_read_as_python_writes_them() {
        // Expected values from CPython 3.13's repr().
        for (x, want) in [
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.5, "1.5"),
            (100.0, "100.0"),
            (1e21, "1e+21"),
            (1e-7, "1e-07"),
            (0.1, "0.1"),
            (123456789.125, "123456789.125"),
            (1765432100.125, "1765432100.125"),
            (-2.5e-300, "-2.5e-300"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (12345678901234567.0, "1.2345678901234568e+16"),
        ] {
            assert_eq!(float_repr(x), want, "{x}");
        }
    }

    #[test]
    fn strings_escape_as_python_does() {
        // CPython 3.13: json.dumps(["\xe9\x07\x7f\U0001F600\u2028"]), with and without ensure_ascii.
        let v = Value::Array(vec![Value::String(
            "\u{e9}\u{7}\u{7f}\u{1F600}\u{2028}".into(),
        )]);
        assert_eq!(
            dumps(&v, Style::RAW),
            "[\"\u{e9}\\u0007\u{7f}\u{1F600}\u{2028}\"]"
        );
        assert_eq!(
            dumps(&v, Style::DEFAULT),
            "[\"\\u00e9\\u0007\\u007f\\ud83d\\ude00\\u2028\"]"
        );
    }
}
