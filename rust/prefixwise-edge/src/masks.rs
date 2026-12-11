//! Volatile values, masked for the `masked` hash (fingerprint.py's masks, ported pattern by pattern).
//!
//! Python's `re` and Rust's regex engines differ in what a word character is: Python's `\w` (and so `\b`) is
//! a letter, a number of any kind or `_` (`str.isalnum`), where the regex crate's also takes combining marks.
//! Each pattern below is Python's with `\w` written as that class and `\b` as lookarounds on it, so a word
//! ends where it ends in Python. `fancy-regex` gives the lookarounds; its matching is backtracking,
//! leftmost-first, as Python's is.

use std::sync::OnceLock;

use fancy_regex::{Captures, Regex};

const W: &str = r"[\p{L}\p{N}_]";

fn b() -> String {
    format!(r"(?:(?<={W})(?!{W})|(?<!{W})(?={W}))")
}

struct Masks {
    date: Regex,
    time: Regex,
    uuid: Regex,
    hex_id: Regex,
    path: Regex,
    number: Regex,
    token_with_digit: Regex,
    alnum_id: Regex,
    data: Regex,
}

fn masks() -> &'static Masks {
    static MASKS: OnceLock<Masks> = OnceLock::new();
    MASKS.get_or_init(|| {
        let b = b();
        let month = format!(
            r"{b}(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?(?![A-Za-z])"
        );
        let weekday = format!(
            r"{b}(?:Mon(?:day)?|Tue(?:s(?:day)?)?|Wed(?:nesday)?|Thu(?:rs(?:day)?)?|Fri(?:day)?|Sat(?:urday)?|Sun(?:day)?){b},?\s+"
        );
        let clock = r"\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:\s*[AP]M)?";
        let zone = r"(?-i:Z|z|UTC|GMT|[ECMP][SD]T|[+-]\d{2}:?\d{2})";
        let tz = format!(r"(?:\s*{zone})?(?![A-Za-z])");
        let day = r"\d{1,2}(?:st|nd|rd|th)?";
        let day31 = r"(?:3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th)?(?!\d)";
        let date = format!(
            r"(?i)(?<!\d)(?:{weekday})?(?:\d{{4}}[-/]\d{{1,2}}[-/]\d{{1,2}}|\d{{1,2}}[-/]\d{{1,2}}[-/]\d{{4}}|{month}\s+{day}\s+{clock}(?:\s+{zone})?\s+\d{{4}}|{month}\s+{day},?\s+\d{{4}}|{day}\.?\s+{month},?\s+\d{{4}}|(?-i:{month})\s+{day31}(?![\d:])|(?<![\d.]){day31}\.?\s+(?-i:{month}))(?:(?:[T ]|,\s*|\s+at\s+)?{clock})?{tz}"
        );
        let wc = r"\p{L}\p{N}_";
        let re = |p: &str| Regex::new(p).unwrap_or_else(|e| panic!("mask pattern {p}: {e}"));
        Masks {
            date: re(&date),
            time: re(&format!(r"(?i){b}{clock}{tz}")),
            uuid: re(&format!(
                r"{b}[0-9a-fA-F]{{8}}-[0-9a-fA-F]{{4}}-[0-9a-fA-F]{{4}}-[0-9a-fA-F]{{4}}-[0-9a-fA-F]{{12}}{b}"
            )),
            hex_id: re(&format!(r"{b}[0-9a-fA-F]{{16,}}{b}")),
            path: re(&format!(
                r#"(?<![{wc}.:/\\])~?/[{wc}.@+%-]+(?:/[{wc}.@+%-]*)+|{b}[A-Za-z]:\\[^\s"'<>|,;]+"#
            )),
            number: re(&format!(r"{b}\d+(?:\.\d+)?{b}")),
            token_with_digit: re(&format!(r"{b}{W}*\d{W}*{b}")),
            alnum_id: re(&format!(r"{b}(?={W}*[A-Za-z])(?={W}*\d){W}+{b}")),
            data: re(
                r#"(?<=")(?:data:[\p{L}\p{N}_.+-]+/[\p{L}\p{N}_.+-]+(?:;[\p{L}\p{N}_=.-]+)*,)?[A-Za-z0-9+/_-]{1024,}={0,2}(?=")"#,
            ),
        }
    })
}

fn has_digit(text: &str) -> bool {
    text.chars()
        .any(|c| c.is_ascii_digit() || (!c.is_ascii() && is_unicode_digit(c)))
}

fn is_unicode_digit(c: char) -> bool {
    static DIGIT: OnceLock<Regex> = OnceLock::new();
    let mut buf = [0u8; 4];
    DIGIT
        .get_or_init(|| Regex::new(r"^\d$").expect("digit"))
        .is_match(c.encode_utf8(&mut buf))
        .unwrap_or(false)
}

/// `pattern.subn(token, text)`.
fn subn(re: &Regex, text: &str, token: &str) -> (String, usize) {
    let mut n = 0;
    let out = re
        .replace_all(text, |_: &Captures| {
            n += 1;
            token.to_string()
        })
        .into_owned();
    (out, n)
}

fn found(re: &Regex, text: &str) -> bool {
    re.is_match(text).unwrap_or(false)
}

/// (the text with volatile values replaced, the kinds found, in order: date, time, id, path, number).
fn mask_plain(text: &str) -> (String, Vec<&'static str>) {
    let m = masks();
    let mut kinds: Vec<&'static str> = Vec::new();
    let mut text = text.to_string();
    let steps: [(&Regex, Option<&str>, &'static str); 7] = [
        (&m.date, Some("<DATE>"), "date"),
        (&m.time, Some("<TIME>"), "time"),
        (&m.uuid, Some("<ID>"), "id"),
        (&m.hex_id, Some("<ID>"), "id"),
        (&m.path, None, "path"),
        (&m.number, Some("<N>"), "number"),
        (&m.token_with_digit, Some("<ID>"), "id"),
    ];
    for (re, token, kind) in steps {
        if std::ptr::eq(re, &m.date) && !has_digit(&text) {
            continue;
        }
        match token {
            None => {
                if found(re, &text) {
                    kinds.push(kind);
                }
            }
            Some(token) => {
                let (out, n) = subn(re, &text, token);
                text = out;
                if n > 0 && !kinds.contains(&kind) {
                    kinds.push(kind);
                }
            }
        }
    }
    (text, kinds)
}

/// `mask_only`: only the given kinds of volatile value masked ("date", "time", "id", "number").
fn mask_only_plain(text: &str, kinds: &[&str]) -> String {
    let m = masks();
    let mut text = text.to_string();
    for kind in ["date", "time", "id", "number"] {
        if !kinds.contains(&kind) {
            continue;
        }
        let patterns: Vec<(&Regex, &str)> = match kind {
            "date" => vec![(&m.date, "<DATE>")],
            "time" => vec![(&m.time, "<TIME>")],
            "id" => vec![
                (&m.uuid, "<ID>"),
                (&m.hex_id, "<ID>"),
                (&m.alnum_id, "<ID>"),
            ],
            _ => vec![(&m.number, "<N>")],
        };
        for (re, token) in patterns {
            if std::ptr::eq(re, &m.date) && !has_digit(&text) {
                continue;
            }
            text = subn(re, &text, token).0;
        }
    }
    text
}

const BREAK_MARK: char = '\u{0}';
const DATA_MARK: char = '\u{1}';

/// A mark after each escaped line break and tab of JSON text (not after an escaped backslash followed by n).
fn mark_breaks(text: &str) -> String {
    if !text.contains('\\') {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len() + 16);
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        out.push(c);
        if c == '\\' {
            if let Some(next) = chars.next() {
                out.push(next);
                if matches!(next, 'n' | 'r' | 't') {
                    out.push(BREAK_MARK);
                }
            }
        }
    }
    out
}

/// mask(text), with JSON text's data strings kept out of it and its line breaks marked (`_masking_json`).
fn masking_json(text: &str, mask: impl FnOnce(&str) -> String) -> String {
    let m = masks();
    let data: Vec<String> = if text.chars().count() >= 1024 {
        m.data
            .find_iter(text)
            .filter_map(|r| r.ok().map(|x| x.as_str().to_string()))
            .collect()
    } else {
        Vec::new()
    };
    let text = if data.is_empty() {
        text.to_string()
    } else {
        m.data
            .replace_all(text, DATA_MARK.to_string().as_str())
            .into_owned()
    };
    let masked: String = mask(&mark_breaks(&text))
        .chars()
        .filter(|c| *c != BREAK_MARK)
        .collect();
    if data.is_empty() {
        return masked;
    }
    let mut out = String::with_capacity(masked.len());
    let mut data = data.into_iter();
    for (i, part) in masked.split(DATA_MARK).enumerate() {
        if i > 0 {
            out.push_str(&data.next().unwrap_or_default());
        }
        out.push_str(part);
    }
    out
}

/// `mask_volatiles_kinds(text, json_text=True)`.
pub fn mask_volatiles_kinds_json(text: &str) -> (String, Vec<&'static str>) {
    let mut kinds = Vec::new();
    let masked = masking_json(text, |plain| {
        let (m, k) = mask_plain(plain);
        kinds = k;
        m
    });
    (masked, kinds)
}

/// `mask_volatiles(text, json_text=True)`.
pub fn mask_volatiles_json(text: &str) -> String {
    mask_volatiles_kinds_json(text).0
}

/// `mask_only(text, kinds, json_text=True)`.
pub fn mask_only_json(text: &str, kinds: &[&str]) -> String {
    masking_json(text, |plain| mask_only_plain(plain, kinds))
}

/// `unspaced_text`: canonical JSON text with every whitespace character inside its strings removed. An escaped
/// backslash followed by n is a literal backslash-n, not a line break, and stays.
pub fn unspaced_text(canonical: &str) -> String {
    let mut out = String::with_capacity(canonical.len());
    let mut rest = canonical;
    while let Some(c) = rest.chars().next() {
        if c == '\\' {
            let after = &rest[1..];
            if let Some(n) = after.chars().next() {
                if matches!(n, 'n' | 'r' | 't' | 'f') {
                    rest = &after[1..];
                    continue;
                }
                if let Some(tail) = after.strip_prefix("u000b") {
                    rest = tail;
                    continue;
                }
                out.push('\\');
                out.push(n);
                rest = &after[n.len_utf8()..];
                continue;
            }
        }
        // Python: " " removed, then `"".join(text.split())` when not ASCII (str.isspace). The control
        // characters among them never appear raw in canonical JSON.
        if c != ' ' && !(c as u32 >= 0x80 && c.is_whitespace()) {
            out.push(c);
        }
        rest = &rest[c.len_utf8()..];
    }
    out
}
