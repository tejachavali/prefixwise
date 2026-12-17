//! Volatile values, masked for the `masked` hash (fingerprint.py's masks, ported pattern by pattern).
//!
//! Python's `re` and Rust's regex engines differ in what a word character is: Python's `\w` (and so `\b`) is
//! a letter, a number of any kind or `_` (`str.isalnum`), where the regex crate's also takes combining marks.
//! Each pattern below is Python's with `\w` written as that class and `\b` as lookarounds on it, so a word
//! ends where it ends in Python. `fancy-regex` gives the lookarounds; its matching is backtracking,
//! leftmost-first, as Python's is.

use std::sync::OnceLock;

use fancy_regex::{Regex, RegexBuilder};
use regex_automata::meta::Regex as Fast;
use regex_automata::{Anchored, Input, MatchKind};

const W: &str = r"[\p{L}\p{N}_]";

/// One of Python's patterns, as three regexes:
/// - `exact`: Python's pattern, `\G`-anchored (it matches only where the search starts), on `fancy-regex`, whose
///   backtracking and lookarounds give Python's leftmost-first matches;
/// - `loose`: the same pattern with every lookaround removed, on `regex-automata` (no backtracking): every match of
///   the exact pattern is one of its matches, so it finds every place where a match may start, quickly;
/// - `longest`: `loose`, reporting the longest match from a place: no exact match from there ends later.
struct Pattern {
    exact: Regex,
    loose: Fast,
    longest: Fast,
    /// Python's pattern as it is: the full scan, for a text where trying candidates would cost more (see
    /// [`matches`]).
    python: Regex,
}

struct Masks {
    date: Pattern,
    time: Pattern,
    uuid: Pattern,
    hex_id: Pattern,
    path: Pattern,
    number: Pattern,
    token_with_digit: Pattern,
    alnum_id: Pattern,
    data: Pattern,
}

/// The patterns, as Python writes them (`strict`), or with every lookaround left out.
fn sources(strict: bool) -> [String; 9] {
    // a lookaround, or nothing
    let la = |s: &str| if strict { s.to_string() } else { String::new() };
    let b = la(&format!(r"(?:(?<={W})(?!{W})|(?<!{W})(?={W}))"));
    let month = format!(
        r"{b}(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?{}",
        la("(?![A-Za-z])")
    );
    let weekday = format!(
        r"{b}(?:Mon(?:day)?|Tue(?:s(?:day)?)?|Wed(?:nesday)?|Thu(?:rs(?:day)?)?|Fri(?:day)?|Sat(?:urday)?|Sun(?:day)?){b},?\s+"
    );
    let clock = r"\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:\s*[AP]M)?";
    let zone = r"(?-i:Z|z|UTC|GMT|[ECMP][SD]T|[+-]\d{2}:?\d{2})";
    let tz = format!(r"(?:\s*{zone})?{}", la("(?![A-Za-z])"));
    let day = r"\d{1,2}(?:st|nd|rd|th)?";
    let day31 = format!(r"(?:3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th)?{}", la(r"(?!\d)"));
    let date = format!(
        r"(?i){}(?:{weekday})?(?:\d{{4}}[-/]\d{{1,2}}[-/]\d{{1,2}}|\d{{1,2}}[-/]\d{{1,2}}[-/]\d{{4}}|{month}\s+{day}\s+{clock}(?:\s+{zone})?\s+\d{{4}}|{month}\s+{day},?\s+\d{{4}}|{day}\.?\s+{month},?\s+\d{{4}}|(?-i:{month})\s+{day31}{}|{}{day31}\.?\s+(?-i:{month}))(?:(?:[T ]|,\s*|\s+at\s+)?{clock})?{tz}",
        la(r"(?<!\d)"),
        la(r"(?![\d:])"),
        la(r"(?<![\d.])"),
    );
    let wc = r"\p{L}\p{N}_";
    [
        date,
        format!(r"(?i){b}{clock}{tz}"),
        format!(
            r"{b}[0-9a-fA-F]{{8}}-[0-9a-fA-F]{{4}}-[0-9a-fA-F]{{4}}-[0-9a-fA-F]{{4}}-[0-9a-fA-F]{{12}}{b}"
        ),
        format!(r"{b}[0-9a-fA-F]{{16,}}{b}"),
        format!(
            r#"{}~?/[{wc}.@+%-]+(?:/[{wc}.@+%-]*)+|{b}[A-Za-z]:\\[^\s"'<>|,;]+"#,
            la(&format!(r"(?<![{wc}.:/\\])"))
        ),
        format!(r"{b}\d+(?:\.\d+)?{b}"),
        format!(r"{b}{W}*\d{W}*{b}"),
        if strict {
            format!(r"{b}(?={W}*[A-Za-z])(?={W}*\d){W}+{b}")
        } else {
            // (a word with a letter and a digit: every match of the lookarounds' pattern is one)
            format!(r"{W}*(?:[A-Za-z]{W}*\d|\d{W}*[A-Za-z]){W}*")
        },
        format!(
            r#"{}(?:data:[\p{{L}}\p{{N}}_.+-]+/[\p{{L}}\p{{N}}_.+-]+(?:;[\p{{L}}\p{{N}}_=.-]+)*,)?[A-Za-z0-9+/_-]{{1024,}}={{0,2}}{}"#,
            la(r#"(?<=")"#),
            la(r#"(?=")"#)
        ),
    ]
}

fn masks() -> &'static Masks {
    static MASKS: OnceLock<Masks> = OnceLock::new();
    MASKS.get_or_init(|| {
        // No backtrack limit: fancy-regex counts backtracks over a whole search, and its default (1,000,000)
        // stops a search through an ordinary 40 kB prompt with an error. Python's `re` has no such limit; each
        // pattern here is linear in practice (a bounded run of alternatives at each position).
        let fancy = |p: &str| {
            RegexBuilder::new(p)
                .backtrack_limit(usize::MAX)
                .build()
                .unwrap_or_else(|e| panic!("mask pattern {p}: {e}"))
        };
        let [date, time, uuid, hex_id, path, number, token_with_digit, alnum_id, data] = {
            let strict = sources(true);
            let loose = sources(false);
            let mut out = strict.iter().zip(loose.iter()).map(|(p, l)| Pattern {
                exact: fancy(&format!(r"\G(?:{p})")),
                loose: Fast::new(l).unwrap_or_else(|e| panic!("mask pattern {l}: {e}")),
                longest: Fast::builder()
                    .configure(Fast::config().match_kind(MatchKind::All))
                    .build(l)
                    .unwrap_or_else(|e| panic!("mask pattern {l}: {e}")),
                python: fancy(p),
            });
            [(); 9].map(|_| out.next().expect("nine patterns"))
        };
        Masks {
            date,
            time,
            uuid,
            hex_id,
            path,
            number,
            token_with_digit,
            alnum_id,
            data,
        }
    })
}

fn has_digit(text: &str) -> bool {
    text.chars()
        .any(|c| c.is_ascii_digit() || (!c.is_ascii() && is_unicode_digit(c)))
}

/// A decimal digit of any script (Python's `\\d`).
pub(crate) fn is_decimal(c: char) -> bool {
    c.is_ascii_digit() || is_unicode_digit(c)
}

fn is_unicode_digit(c: char) -> bool {
    static DIGIT: OnceLock<Fast> = OnceLock::new();
    let mut buf = [0u8; 4];
    DIGIT
        .get_or_init(|| Fast::new(r"^\d$").expect("digit"))
        .is_match(&*c.encode_utf8(&mut buf))
}

/// Every match of the pattern in `text`, in order, as Python's `finditer` gives them (leftmost-first, each search
/// starting where the last match ended), without running the backtracking engine across the whole text:
/// - the loose regex finds the next place a match may start (no exact match starts before it);
/// - the exact one is tried there, anchored, on the text up to one character past the longest loose match from
///   there. No exact match from there ends later (each is a loose match), and the lookarounds of these patterns read
///   at most one character past where a match ends, so the text after that cannot change the result; the text
///   before is all there for the lookbehinds.
///
/// Trying a candidate costs the length of its window, and a long run of characters a loose pattern takes (16 kB of
/// hex digits) makes every position in it a candidate whose window is the rest of the run. So the windows tried are
/// counted, and past a budget a few times the text's length the rest of the text is searched the old way, with
/// Python's pattern across it: the same matches (the same pattern, from the same place), at no more than the old
/// cost.
///
/// A search that fails (it cannot, with no backtrack limit, but an error must never reach the request path) ends the
/// list there: the rest of the text is left as it is.
fn matches(p: &Pattern, text: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if std::ptr::eq(p, &masks().data) {
        // Data needs a run of 1,024 base64 characters, which candidates one character apart would walk again and
        // again: where the loose pattern finds none there is no match; where it does, a full scan.
        if p.loose.is_match(text) {
            full_scan_from(p, text, 0, &mut out);
        }
        return out;
    }
    let mut pos = 0;
    let mut budget = 4 * text.len() + 4096;
    while pos <= text.len() {
        if budget == 0 {
            full_scan_from(p, text, pos, &mut out);
            break;
        }
        let Some(found) = p.loose.search(&Input::new(text).span(pos..text.len())) else {
            break;
        };
        let start = found.start();
        let reach = p
            .longest
            .search(
                &Input::new(text)
                    .span(start..text.len())
                    .anchored(Anchored::Yes),
            )
            .map_or(start, |m| m.end());
        let end = reach + text[reach..].chars().next().map_or(0, char::len_utf8);
        budget = budget.saturating_sub(end - start + 1);
        match p.exact.find_from_pos(&text[..end], start) {
            Ok(Some(m)) if m.end() > m.start() => {
                out.push((m.start(), m.end()));
                pos = m.end();
            }
            Ok(_) => {
                // not here: the next place, one character on
                pos = start + text[start..].chars().next().map_or(1, char::len_utf8);
            }
            Err(_) => break,
        }
    }
    out
}

/// Python's pattern across the text from `pos`, as `finditer` continues.
fn full_scan_from(p: &Pattern, text: &str, mut pos: usize, out: &mut Vec<(usize, usize)>) {
    while pos <= text.len() {
        match p.python.find_from_pos(text, pos) {
            Ok(Some(m)) if m.end() > m.start() => {
                out.push((m.start(), m.end()));
                pos = m.end();
            }
            _ => return, // (no match is ever empty here; and none past an error)
        }
    }
}

/// `pattern.subn(token, text)`.
fn subn(re: &Pattern, text: &str, token: &str) -> (String, usize) {
    let found = matches(re, text);
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for &(start, end) in &found {
        out.push_str(&text[last..start]);
        out.push_str(token);
        last = end;
    }
    out.push_str(&text[last..]);
    (out, found.len())
}

fn found(re: &Pattern, text: &str) -> bool {
    !matches(re, text).is_empty()
}

/// The date pattern is not run on text with no digit (Python's `_DATE_HINT_RE`): every date has one, and it is
/// the costliest pattern.
fn skipped(re: &Pattern, text: &str) -> bool {
    std::ptr::eq(re, &masks().date) && !has_digit(text)
}

/// (the text with volatile values replaced, the kinds found, in order: date, time, id, path, number).
fn mask_plain(text: &str) -> (String, Vec<&'static str>) {
    let m = masks();
    let mut kinds: Vec<&'static str> = Vec::new();
    let mut text = text.to_string();
    let steps: [(&Pattern, Option<&str>, &'static str); 7] = [
        (&m.date, Some("<DATE>"), "date"),
        (&m.time, Some("<TIME>"), "time"),
        (&m.uuid, Some("<ID>"), "id"),
        (&m.hex_id, Some("<ID>"), "id"),
        (&m.path, None, "path"),
        (&m.number, Some("<N>"), "number"),
        (&m.token_with_digit, Some("<ID>"), "id"),
    ];
    for (re, token, kind) in steps {
        if skipped(re, &text) {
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
        let patterns: Vec<(&Pattern, &str)> = match kind {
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
            if skipped(re, &text) {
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
    let spans = if text.chars().count() >= 1024 {
        matches(&m.data, text)
    } else {
        Vec::new()
    };
    let data: Vec<String> = spans.iter().map(|&(a, b)| text[a..b].to_string()).collect();
    let text = if data.is_empty() {
        text.to_string()
    } else {
        subn(&m.data, text, &DATA_MARK.to_string()).0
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

/// What the masks write in place of a value (fingerprint.py's `_PLACEHOLDERS`).
const PLACEHOLDERS: [&str; 4] = ["<DATE>", "<TIME>", "<ID>", "<N>"];

/// The number of characters (Python's `len`) before byte offset `at` of `text`.
fn chars_before(text: &str, at: usize) -> usize {
    text[..at].chars().count()
}

/// `first_volatile(text, json_text=True, done=(masked, kinds))`: where the first volatile value of JSON text sits,
/// in thousandths of its length (in characters, as Python counts them): the first of any kind the masks replace, the
/// first date or time, the first id; -1 for none. A placeholder written in the text itself caps every position at
/// its own. `masked` and `kinds` are [`mask_volatiles_kinds_json`]'s answer for this text.
pub fn first_volatile_json(text: &str, masked: &str, kinds: &[&str]) -> (i64, i64, i64) {
    if masked == text {
        return (-1, -1, -1);
    }
    let n = text.chars().count() as i64;
    let marked = mark_breaks(text);
    let literal = PLACEHOLDERS
        .iter()
        .filter_map(|t| text.find(t).map(|at| chars_before(text, at) as i64))
        .min();
    let cap = literal.map_or(1000, |at| 1000 * at / n);
    let capped = |at: i64| if at >= 0 { at.min(cap) } else { at };
    let m = masks();
    let first = |wanted: &[&str]| -> i64 {
        let mut starts = Vec::new();
        for kind in wanted {
            if !kinds.contains(kind) {
                continue;
            }
            let patterns: &[&Pattern] = match *kind {
                "date" => &[&m.date],
                "time" => &[&m.time],
                _ => &[&m.uuid, &m.hex_id, &m.alnum_id],
            };
            for p in patterns {
                if let Some(&(at, _)) = matches(p, &marked).first() {
                    starts.push(at);
                }
            }
        }
        let Some(at) = starts.into_iter().min() else {
            return -1;
        };
        let before = &marked[..at];
        let chars = before.chars().count() - before.chars().filter(|c| *c == BREAK_MARK).count();
        1000 * chars as i64 / n
    };
    let common = text
        .chars()
        .zip(masked.chars())
        .take_while(|(a, b)| a == b)
        .count() as i64;
    (
        capped(1000 * common / n),
        capped(first(&["date", "time"])),
        capped(first(&["id"])),
    )
}

/// `mask_volatiles(text, json_text=True)`.
pub fn mask_volatiles_json(text: &str) -> String {
    mask_volatiles_kinds_json(text).0
}

/// `mask_only(text, kinds, json_text=True)`.
pub fn mask_only_json(text: &str, kinds: &[&str]) -> String {
    masking_json(text, |plain| mask_only_plain(plain, kinds))
}

/// The (start, end) byte spans of JSON text's data strings (`_DATA_RE`): whole strings of base64, 1 KB or longer.
pub fn data_spans(text: &str) -> Vec<(usize, usize)> {
    matches(&masks().data, text)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_large_block_is_masked_to_its_end() {
        // fancy-regex's default backtrack limit, counted over a whole search, made the date pattern stop matching
        // about 85 kB into a block, with no error: these dates stayed unmasked.
        let text = format!(
            "\"{}{}\"",
            "step 9 of the run.\\n".repeat(6000),
            "checked on 2026-11-07 at 10:00.\\n".repeat(3)
        );
        let start = std::time::Instant::now();
        let (masked, kinds) = mask_volatiles_kinds_json(&text);
        let want = format!(
            "\"{}{}\"",
            "step <N> of the run.\\n".repeat(6000),
            "checked on <DATE>.\\n".repeat(3)
        );
        assert_eq!(masked, want);
        assert_eq!(kinds, ["date", "number"]);
        assert!(start.elapsed().as_secs() < 30, "took {:?}", start.elapsed());
    }
}

#[cfg(test)]
mod same_as_a_full_scan {
    use super::*;

    /// A small deterministic generator (no extra dependency).
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn pick<'a>(&mut self, xs: &[&'a str]) -> &'a str {
            xs[(self.next() % xs.len() as u64) as usize]
        }
    }

    /// Pieces of text with every kind of volatile value, near misses, and what surrounds them in a prompt's JSON.
    const PIECES: [&str; 67] = [
        "2026-12-11",
        "12/11/2026",
        "11.12.2026",
        "Dec 11, 2026",
        "11 December 2026",
        "Thursday, Dec 11 10:30:00 UTC 2026",
        "Mon, 5 Jan 2026",
        "December 5th",
        "5th Dec",
        "Sept. 3",
        "at 10:00",
        "T10:00:00Z",
        "10:30 PM",
        "23:59:59.123",
        "+05:30",
        "GMT",
        "PST",
        "3:4",
        "2026-13-45",
        "1999",
        "2026/1/2",
        "Jan",
        "May 5",
        "may 5",
        "March 32",
        "1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed",
        "deadbeefdeadbeef",
        "DEADBEEF0123456789",
        "abc123",
        "x1",
        "v2.0",
        "3.14",
        "42",
        "007",
        "1,000",
        "\u{663}\u{664}",
        "\u{b2}",
        "\u{e9}",
        "e\u{301}",
        "\u{df}",
        "\u{65e5}\u{672c}",
        "_x9",
        "a_b",
        "/usr/local/bin",
        "~/src/a.rs",
        "C:\\Users\\x",
        "./rel/path",
        "a/b/c",
        "http://x.y/z",
        "\\n",
        "\\t",
        "\u{0}",
        "\u{1}",
        " ",
        "  ",
        "\n",
        ",",
        ".",
        ":",
        "\"",
        "'",
        "<",
        ">",
        "|",
        ";",
        "-",
        "/",
    ];

    fn text(rng: &mut Rng) -> String {
        let n = 1 + rng.next() % 120;
        let mut t = String::new();
        for _ in 0..n {
            t.push_str(rng.pick(&PIECES));
            if rng.next().is_multiple_of(3) {
                t.push(' ');
            }
        }
        if rng.next().is_multiple_of(25) {
            // a long run of what one loose pattern takes (the budget's fall-back to a full scan)
            let run = rng.pick(&["deadbeef", "a", "1", "ab1", "QUJD", "x_9"]);
            t.push_str(&run.repeat(600 + (rng.next() % 900) as usize));
            t.push_str(rng.pick(&["z", "\"", " ", "", "-"]));
        }
        if rng.next().is_multiple_of(40) {
            // a data run between quotes, sometimes with a data: prefix
            t.push('"');
            if rng.next().is_multiple_of(2) {
                t.push_str("data:image/png;base64,");
            }
            t.push_str(&"QUJD".repeat(300));
            t.push_str("==\"");
        }
        t
    }

    fn full_scan(re: &Regex, text: &str) -> Vec<(usize, usize)> {
        re.find_iter(text)
            .map(|m| m.unwrap())
            .map(|m| (m.start(), m.end()))
            .collect()
    }

    #[test]
    fn the_longest_regex_reports_the_longest_match() {
        let longest = Fast::builder()
            .configure(Fast::config().match_kind(MatchKind::All))
            .build("a|ab|abc")
            .unwrap();
        let m = longest.search(&Input::new("xabcd").span(1..5).anchored(Anchored::Yes));
        assert_eq!(m.map(|m| m.end()), Some(4));
    }

    #[test]
    fn every_pattern_finds_what_a_full_scan_finds() {
        let m = masks();
        let pats: [(&str, &Pattern); 9] = [
            ("date", &m.date),
            ("time", &m.time),
            ("uuid", &m.uuid),
            ("hex_id", &m.hex_id),
            ("path", &m.path),
            ("number", &m.number),
            ("token_with_digit", &m.token_with_digit),
            ("alnum_id", &m.alnum_id),
            ("data", &m.data),
        ];
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut found = [0usize; 9];
        // (fewer in a debug build, where each search is slower)
        for _ in 0..if cfg!(debug_assertions) { 2500 } else { 8000 } {
            let t = text(&mut rng);
            for (i, (name, p)) in pats.iter().enumerate() {
                let want = full_scan(&p.python, &t);
                found[i] += want.len();
                assert_eq!(matches(p, &t), want, "{name} on {t:?}");
            }
        }
        // (each pattern matched something, or the test says nothing about it)
        assert!(found.iter().all(|n| *n > 0), "{found:?}");
    }
}

#[cfg(test)]
mod worst_case_timing {
    use super::*;

    #[test]
    #[ignore]
    fn adversarial_runs() {
        let m = masks();
        let cases: [(&str, String, &Pattern); 6] = [
            ("hex run", "deadbeef".repeat(2000) + "z", &m.hex_id),
            ("data run", "a".repeat(16000) + "\"", &m.data),
            ("digit run", "1".repeat(16000) + "x", &m.number),
            ("word+digit run", "ab1".repeat(5333) + "!", &m.alnum_id),
            ("word run", "a".repeat(16000) + "1", &m.token_with_digit),
            ("date-ish", "2026-12-".repeat(2000), &m.date),
        ];
        for (name, text, p) in cases {
            let t = std::time::Instant::now();
            let new = matches(p, &text);
            let new_t = t.elapsed();
            let t = std::time::Instant::now();
            let old: Vec<(usize, usize)> = p
                .python
                .find_iter(&text)
                .map(|m| m.unwrap())
                .map(|m| (m.start(), m.end()))
                .collect();
            let old_t = t.elapsed();
            assert_eq!(new, old, "{name}");
            eprintln!(
                "{name:<16} new {:>9.3} ms   old full scan {:>9.3} ms",
                new_t.as_secs_f64() * 1e3,
                old_t.as_secs_f64() * 1e3
            );
        }
    }
}
