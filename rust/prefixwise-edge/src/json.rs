//! JSON as the Python edge reads it, without changing the host's `serde_json`.
//!
//! The edge must hash a body as Python's `json.loads` reads it: objects in the order their keys were sent, and
//! numbers as written (an integer keeps every digit; `1.0` stays a float). `serde_json` does that only with its
//! `preserve_order` and `arbitrary_precision` features, and Cargo turns a feature on for every crate in a build
//! that uses the same `serde_json`: a gateway that added this crate would then send its own JSON in another key
//! order, and read numbers differently. So this module reads JSON itself (RFC 8259, as `json.loads` accepts it,
//! less `NaN` / `Infinity`), into a [`Value`] with the methods of `serde_json::Value` this crate uses.
//!
//! A gateway hands a body in as the bytes it sent ([`from_slice`]) or as its own `serde_json::Value`, which is
//! written with `serde_json::to_vec` (what `reqwest`'s `.json()` sends) and read back here: the order the host's
//! `serde_json` writes is the order the provider received.

use std::fmt;

/// How deep arrays and objects may nest (as `serde_json`'s default).
const MAX_DEPTH: usize = 128;

/// A JSON value, its objects in the order their keys were read.
#[derive(Clone, Debug, Default)]
pub enum Value {
    #[default]
    Null,
    Bool(bool),
    Number(Number),
    String(String),
    Array(Vec<Value>),
    Object(Map<String, Value>),
}

/// A number as written: the literal JSON text (validated), so an integer keeps every digit and a float keeps the
/// text Python reads it from.
#[derive(Clone, Debug)]
pub struct Number(String);

/// An object: its entries in the order they were read. A key read twice keeps its first place and its last value
/// (as a Python dict does).
#[derive(Clone, Debug)]
pub struct Map<K, V> {
    entries: Vec<(K, V)>,
}

static NULL: Value = Value::Null;

impl Number {
    /// The literal text.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Written with a fraction or an exponent (Python reads it as a float).
    pub fn is_f64(&self) -> bool {
        self.0.contains(['.', 'e', 'E'])
    }

    /// An integer's digits with no sign when it is zero (`-0` is 0, as in Python).
    fn int_text(&self) -> &str {
        match self.0.strip_prefix('-') {
            Some(digits) if digits.bytes().all(|b| b == b'0') => digits,
            _ => &self.0,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        if self.is_f64() {
            None
        } else {
            self.int_text().parse().ok()
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        if self.is_f64() {
            None
        } else {
            self.int_text().parse().ok()
        }
    }

    /// The nearest float; infinite past f64's range (`1e400`, as Python reads it; a 400-digit integer, which
    /// Python's `float()` refuses).
    pub fn as_f64(&self) -> Option<f64> {
        self.0.parse().ok()
    }
}

/// Equal by value, as Python's `==` on what `json.loads` read: integers exactly (`-0 == 0`), and a float with
/// anything through f64 (Python compares an integer beyond 2^53 with a float exactly; this crate never does).
impl PartialEq for Number {
    fn eq(&self, other: &Number) -> bool {
        if self.is_f64() || other.is_f64() {
            self.as_f64() == other.as_f64()
        } else {
            self.int_text() == other.int_text()
        }
    }
}

impl From<i64> for Number {
    fn from(n: i64) -> Number {
        Number(n.to_string())
    }
}

impl From<u64> for Number {
    fn from(n: u64) -> Number {
        Number(n.to_string())
    }
}

impl std::str::FromStr for Number {
    type Err = Error;

    /// A JSON number literal.
    fn from_str(s: &str) -> Result<Number, Error> {
        match from_str(s)? {
            Value::Number(n) => Ok(n),
            _ => Err(Error {
                offset: 0,
                reason: "not a number",
                python_reads: false,
            }),
        }
    }
}

impl fmt::Display for Number {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl<K, V> Default for Map<K, V> {
    fn default() -> Map<K, V> {
        Map {
            entries: Vec::new(),
        }
    }
}

impl<V> Map<String, V> {
    pub fn new() -> Map<String, V> {
        Map::default()
    }

    pub fn get(&self, key: &str) -> Option<&V> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut V> {
        self.entries
            .iter_mut()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    /// Sets `key`: in its place when present (returning the old value), else at the end.
    pub fn insert(&mut self, key: String, value: V) -> Option<V> {
        match self.get_mut(&key) {
            Some(slot) => Some(std::mem::replace(slot, value)),
            None => {
                self.entries.push((key, value));
                None
            }
        }
    }

    /// Removes `key`, keeping the others in order.
    pub fn shift_remove(&mut self, key: &str) -> Option<V> {
        let i = self.entries.iter().position(|(k, _)| k == key)?;
        Some(self.entries.remove(i).1)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &V)> {
        self.entries.iter().map(|(k, v)| (k, v))
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&String, &mut V)> {
        self.entries.iter_mut().map(|(k, v)| (&*k, v))
    }

    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.entries.iter().map(|(k, _)| k)
    }

    /// Keeps the entries for which `f` is true, in order.
    pub fn retain(&mut self, mut f: impl FnMut(&String, &mut V) -> bool) {
        self.entries.retain_mut(|(k, v)| f(k, v));
    }
}

impl<'a, V> IntoIterator for &'a Map<String, V> {
    type Item = (&'a String, &'a V);
    type IntoIter = std::iter::Map<
        std::slice::Iter<'a, (String, V)>,
        fn(&'a (String, V)) -> (&'a String, &'a V),
    >;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter().map(|(k, v)| (k, v))
    }
}

impl<V> IntoIterator for Map<String, V> {
    type Item = (String, V);
    type IntoIter = std::vec::IntoIter<(String, V)>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

/// (Linear in the number of entries: a key given twice keeps its first place and its last value.)
impl<V> FromIterator<(String, V)> for Map<String, V> {
    fn from_iter<I: IntoIterator<Item = (String, V)>>(iter: I) -> Map<String, V> {
        let mut m = Map::new();
        let mut seen: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for (k, v) in iter {
            match seen.get(&k) {
                Some(&i) => m.entries[i].1 = v,
                None => {
                    seen.insert(k.clone(), m.entries.len());
                    m.entries.push((k, v));
                }
            }
        }
        m
    }
}

/// `map["key"]`: null when absent.
impl std::ops::Index<&str> for Map<String, Value> {
    type Output = Value;

    fn index(&self, key: &str) -> &Value {
        self.get(key).unwrap_or(&NULL)
    }
}

/// Equal as Python's dicts are: the same keys with equal values, in any order.
impl<V: PartialEq> PartialEq for Map<String, V> {
    fn eq(&self, other: &Map<String, V>) -> bool {
        self.len() == other.len() && self.iter().all(|(k, v)| other.get(k) == Some(v))
    }
}

/// Equal as Python's `==` on what `json.loads` read: numbers by value ([`Number`]'s `==`), objects as dicts.
impl PartialEq for Value {
    fn eq(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::Null, Value::Null) => true,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Number(a), Value::Number(b)) => a == b,
            (Value::String(a), Value::String(b)) => a == b,
            (Value::Array(a), Value::Array(b)) => a == b,
            (Value::Object(a), Value::Object(b)) => a == b,
            _ => false,
        }
    }
}

impl Value {
    /// A key of an object, or an element of an array; None for anything else.
    pub fn get<I: Index>(&self, index: I) -> Option<&Value> {
        index.index_into(self)
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut Value> {
        match self {
            Value::Object(m) => m.get_mut(key),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&Vec<Value>> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&Map<String, Value>> {
        match self {
            Value::Object(m) => Some(m),
            _ => None,
        }
    }

    pub fn as_object_mut(&mut self) -> Option<&mut Map<String, Value>> {
        match self {
            Value::Object(m) => Some(m),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Number(n) => n.as_i64(),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::Number(n) => n.as_u64(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Number(n) => n.as_f64(),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    pub fn is_object(&self) -> bool {
        matches!(self, Value::Object(_))
    }

    /// The value, leaving null in its place.
    pub fn take(&mut self) -> Value {
        std::mem::take(self)
    }
}

/// What [`Value::get`] and `value[...]` take: an object's key or an array's position.
pub trait Index {
    fn index_into<'v>(&self, v: &'v Value) -> Option<&'v Value>;
}

impl Index for str {
    fn index_into<'v>(&self, v: &'v Value) -> Option<&'v Value> {
        v.as_object().and_then(|m| m.get(self))
    }
}

impl Index for String {
    fn index_into<'v>(&self, v: &'v Value) -> Option<&'v Value> {
        self.as_str().index_into(v)
    }
}

impl Index for usize {
    fn index_into<'v>(&self, v: &'v Value) -> Option<&'v Value> {
        v.as_array().and_then(|a| a.get(*self))
    }
}

impl<T: Index + ?Sized> Index for &T {
    fn index_into<'v>(&self, v: &'v Value) -> Option<&'v Value> {
        (**self).index_into(v)
    }
}

/// `value["key"]`, `value[0]`: null when absent (as `serde_json`).
impl<I: Index> std::ops::Index<I> for Value {
    type Output = Value;

    fn index(&self, index: I) -> &Value {
        index.index_into(self).unwrap_or(&NULL)
    }
}

/// Compact JSON (`{"a":1}`): keys in their order, numbers as written, strings escaped as JSON. Not Python's
/// `json.dumps` (the hashes are of that: `crate::pyjson`).
impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Null => f.write_str("null"),
            Value::Bool(b) => write!(f, "{b}"),
            Value::Number(n) => write!(f, "{n}"),
            Value::String(s) => {
                let mut out = String::new();
                crate::pyjson::write_str(&mut out, s, false);
                f.write_str(&out)
            }
            Value::Array(a) => {
                f.write_str("[")?;
                for (i, v) in a.iter().enumerate() {
                    if i > 0 {
                        f.write_str(",")?;
                    }
                    write!(f, "{v}")?;
                }
                f.write_str("]")
            }
            Value::Object(m) => {
                f.write_str("{")?;
                for (i, (k, v)) in m.iter().enumerate() {
                    if i > 0 {
                        f.write_str(",")?;
                    }
                    let mut key = String::new();
                    crate::pyjson::write_str(&mut key, k, false);
                    write!(f, "{key}:{v}")?;
                }
                f.write_str("}")
            }
        }
    }
}

impl From<bool> for Value {
    fn from(b: bool) -> Value {
        Value::Bool(b)
    }
}

impl From<&str> for Value {
    fn from(s: &str) -> Value {
        Value::String(s.to_string())
    }
}

impl From<String> for Value {
    fn from(s: String) -> Value {
        Value::String(s)
    }
}

impl From<i64> for Value {
    fn from(n: i64) -> Value {
        Value::Number(n.into())
    }
}

impl From<u64> for Value {
    fn from(n: u64) -> Value {
        Value::Number(n.into())
    }
}

impl From<Map<String, Value>> for Value {
    fn from(m: Map<String, Value>) -> Value {
        Value::Object(m)
    }
}

impl From<Vec<Value>> for Value {
    fn from(a: Vec<Value>) -> Value {
        Value::Array(a)
    }
}

/// A gateway's own `serde_json::Value`, as `serde_json::to_vec` writes it (what `reqwest`'s `.json()` sends), read
/// back here: keys in the order the host's `serde_json` writes them.
impl From<&serde_json::Value> for Value {
    fn from(v: &serde_json::Value) -> Value {
        serde_json::to_vec(v)
            .ok()
            .and_then(|b| from_slice(&b).ok())
            .unwrap_or_default()
    }
}

/// A JSON document as a gateway hands it in: this crate's [`Value`], the gateway's own `serde_json::Value`, or the
/// bytes sent. It is kept as it was given and read only when the record is built, on the edge's own thread: nothing
/// is parsed or written on the request path.
#[derive(Clone, Debug)]
pub enum Body {
    Value(Value),
    Host(serde_json::Value),
    /// The bytes sent: a `bytes::Bytes` is shared, so a gateway hands in what it sent without a copy.
    Bytes(bytes::Bytes),
}

impl Default for Body {
    fn default() -> Body {
        Body::Value(Value::Null)
    }
}

impl Body {
    /// Its length when known without work (bytes), else 0.
    pub(crate) fn known_len(&self) -> usize {
        match self {
            Body::Bytes(b) => b.len(),
            _ => 0,
        }
    }

    /// Its length as JSON text (the bytes, or as written): work, for the edge's thread only.
    pub(crate) fn len(&self) -> usize {
        match self {
            Body::Bytes(b) => b.len(),
            Body::Host(v) => serde_json::to_vec(v).map_or(0, |b| b.len()),
            Body::Value(v) => v.to_string().len(),
        }
    }

    /// The document as the Python edge reads it. A gateway's `serde_json::Value` is written as `serde_json::to_vec`
    /// writes it (what `reqwest`'s `.json()` sends) and read back here. Null when it is not JSON this crate reads
    /// (bytes that are not JSON; a value nested past 128 levels).
    pub fn read(&self) -> std::borrow::Cow<'_, Value> {
        use std::borrow::Cow;
        match self {
            Body::Value(v) => Cow::Borrowed(v),
            Body::Host(v) => Cow::Owned(Value::from(v)),
            Body::Bytes(b) => Cow::Owned(from_slice(b).unwrap_or_default()),
        }
    }
}

/// Equal when they read as equal JSON.
impl PartialEq for Body {
    fn eq(&self, other: &Body) -> bool {
        self.read() == other.read()
    }
}

impl From<Value> for Body {
    fn from(v: Value) -> Body {
        Body::Value(v)
    }
}

impl From<serde_json::Value> for Body {
    fn from(v: serde_json::Value) -> Body {
        Body::Host(v)
    }
}

impl From<bytes::Bytes> for Body {
    fn from(b: bytes::Bytes) -> Body {
        Body::Bytes(b)
    }
}

impl From<Vec<u8>> for Body {
    fn from(b: Vec<u8>) -> Body {
        Body::Bytes(b.into())
    }
}

impl From<&[u8]> for Body {
    fn from(b: &[u8]) -> Body {
        Body::Bytes(bytes::Bytes::copy_from_slice(b))
    }
}

/// Why some bytes are not JSON this module reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub offset: usize,
    pub reason: &'static str,
    /// Python's `json.loads` reads it (`NaN`, `Infinity`, a lone surrogate, nesting past 128 levels): the text is
    /// JSON to the Python edge, which this crate cannot hold.
    pub python_reads: bool,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "not JSON at byte {}: {}", self.offset, self.reason)
    }
}

impl std::error::Error for Error {}

/// Reads one JSON document (whitespace around it allowed).
pub fn from_slice(bytes: &[u8]) -> Result<Value, Error> {
    // (a UTF-8 byte order mark, which `json.loads` skips in bytes)
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    let mut p = Parser { b: bytes, i: 0 };
    p.ws();
    let v = p.value(0)?;
    p.ws();
    if p.i != bytes.len() {
        return Err(p.err("trailing characters"));
    }
    Ok(v)
}

pub fn from_str(s: &str) -> Result<Value, Error> {
    from_slice(s.as_bytes())
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn err(&self, reason: &'static str) -> Error {
        Error {
            offset: self.i,
            reason,
            python_reads: false,
        }
    }

    /// What Python reads and this crate cannot hold.
    fn unheld(&self, reason: &'static str) -> Error {
        Error {
            python_reads: true,
            ..self.err(reason)
        }
    }

    fn ws(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.b.get(self.i) {
            self.i += 1;
        }
    }

    fn eat(&mut self, lit: &[u8]) -> bool {
        if self.b[self.i..].starts_with(lit) {
            self.i += lit.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self, depth: usize) -> Result<Value, Error> {
        match self.b.get(self.i) {
            None => Err(self.err("unexpected end")),
            Some(b'{') => {
                if depth >= MAX_DEPTH {
                    return Err(self.unheld("nested too deep"));
                }
                self.i += 1;
                let mut m = Map::new();
                // (where each key is, so a key read twice is found without a scan: an object can have many keys)
                let mut seen: std::collections::HashMap<String, usize> =
                    std::collections::HashMap::new();
                self.ws();
                if self.eat(b"}") {
                    return Ok(Value::Object(m));
                }
                loop {
                    self.ws();
                    if self.b.get(self.i) != Some(&b'"') {
                        return Err(self.err("expected a key"));
                    }
                    let k = self.string()?;
                    self.ws();
                    if !self.eat(b":") {
                        return Err(self.err("expected ':'"));
                    }
                    self.ws();
                    let v = self.value(depth + 1)?;
                    match seen.get(&k) {
                        Some(&i) => m.entries[i].1 = v,
                        None => {
                            seen.insert(k.clone(), m.entries.len());
                            m.entries.push((k, v));
                        }
                    }
                    self.ws();
                    if self.eat(b",") {
                        continue;
                    }
                    if self.eat(b"}") {
                        return Ok(Value::Object(m));
                    }
                    return Err(self.err("expected ',' or '}'"));
                }
            }
            Some(b'[') => {
                if depth >= MAX_DEPTH {
                    return Err(self.unheld("nested too deep"));
                }
                self.i += 1;
                let mut a = Vec::new();
                self.ws();
                if self.eat(b"]") {
                    return Ok(Value::Array(a));
                }
                loop {
                    self.ws();
                    a.push(self.value(depth + 1)?);
                    self.ws();
                    if self.eat(b",") {
                        continue;
                    }
                    if self.eat(b"]") {
                        return Ok(Value::Array(a));
                    }
                    return Err(self.err("expected ',' or ']'"));
                }
            }
            Some(b'"') => Ok(Value::String(self.string()?)),
            Some(b't') if self.eat(b"true") => Ok(Value::Bool(true)),
            Some(b'f') if self.eat(b"false") => Ok(Value::Bool(false)),
            Some(b'n') if self.eat(b"null") => Ok(Value::Null),
            Some(b'N' | b'I' | b'-')
                if [&b"NaN"[..], b"Infinity", b"-Infinity"]
                    .iter()
                    .any(|w| self.b[self.i..].starts_with(w)) =>
            {
                Err(self.unheld("NaN or Infinity"))
            }
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(_) => Err(self.err("unexpected character")),
        }
    }

    fn number(&mut self) -> Result<Value, Error> {
        let start = self.i;
        let digits = |p: &mut Parser| {
            let s = p.i;
            while p.b.get(p.i).is_some_and(u8::is_ascii_digit) {
                p.i += 1;
            }
            p.i - s
        };
        self.eat(b"-");
        match self.b.get(self.i) {
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => {
                digits(self);
            }
            _ => return Err(self.err("expected a digit")),
        }
        if self.eat(b".") && digits(self) == 0 {
            return Err(self.err("expected a digit after '.'"));
        }
        if let Some(b'e' | b'E') = self.b.get(self.i) {
            self.i += 1;
            if let Some(b'+' | b'-') = self.b.get(self.i) {
                self.i += 1;
            }
            if digits(self) == 0 {
                return Err(self.err("expected a digit in the exponent"));
            }
        }
        // (ASCII only: the slice is valid UTF-8)
        let text = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| self.err("number"))?;
        Ok(Value::Number(Number(text.to_string())))
    }

    fn hex4(&mut self) -> Result<u32, Error> {
        let h = self
            .b
            .get(self.i..self.i + 4)
            .ok_or_else(|| self.err("short \\u escape"))?;
        // (exactly four hex digits: from_str_radix alone would take a sign, `\u+041`, which json.loads refuses)
        if !h.iter().all(u8::is_ascii_hexdigit) {
            return Err(self.err("bad \\u escape"));
        }
        let s = std::str::from_utf8(h).map_err(|_| self.err("bad \\u escape"))?;
        let n = u32::from_str_radix(s, 16).map_err(|_| self.err("bad \\u escape"))?;
        self.i += 4;
        Ok(n)
    }

    fn string(&mut self) -> Result<String, Error> {
        self.i += 1; // the opening quote
        let mut out = String::new();
        loop {
            let run = self.i;
            while let Some(&c) = self.b.get(self.i) {
                if c == b'"' || c == b'\\' || c < 0x20 {
                    break;
                }
                self.i += 1;
            }
            out.push_str(
                std::str::from_utf8(&self.b[run..self.i]).map_err(|_| self.err("not UTF-8"))?,
            );
            match self.b.get(self.i) {
                None => return Err(self.err("unterminated string")),
                Some(b'"') => {
                    self.i += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.i += 1;
                    let e = *self
                        .b
                        .get(self.i)
                        .ok_or_else(|| self.err("unterminated string"))?;
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            let c = if (0xD800..0xDC00).contains(&hi) {
                                // a surrogate pair; a lone surrogate cannot be held in a Rust string
                                if !self.eat(b"\\u") {
                                    return Err(self.unheld("lone surrogate"));
                                }
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return Err(self.unheld("lone surrogate"));
                                }
                                0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                            } else if (0xDC00..0xE000).contains(&hi) {
                                return Err(self.unheld("lone surrogate"));
                            } else {
                                hi
                            };
                            out.push(char::from_u32(c).ok_or_else(|| self.err("bad \\u escape"))?);
                        }
                        _ => return Err(self.err("bad escape")),
                    }
                }
                Some(_) => return Err(self.err("control character in a string")),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_keep_their_order_and_numbers_their_text() {
        let v = from_str(r#"{"b": 1, "a": [1.0, 12345678901234567890123, -0.5e-3], "c": {"z": null, "y": true}}"#)
            .unwrap();
        let keys: Vec<&String> = v.as_object().unwrap().keys().collect();
        assert_eq!(keys, ["b", "a", "c"]);
        let a = v["a"].as_array().unwrap();
        let texts: Vec<String> = a
            .iter()
            .map(|n| match n {
                Value::Number(n) => n.to_string(),
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(texts, ["1.0", "12345678901234567890123", "-0.5e-3"]);
        assert_eq!(v["c"]["y"], Value::Bool(true));
        assert!(v["missing"]["deeper"].is_null());
    }

    #[test]
    fn a_key_read_twice_keeps_its_place_and_its_last_value() {
        let v = from_str(r#"{"a": 1, "b": 2, "a": 3}"#).unwrap();
        let entries: Vec<(String, String)> = v
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.as_i64().unwrap().to_string()))
            .collect();
        assert_eq!(
            entries,
            [("a".into(), "3".into()), ("b".into(), "2".into())]
        );
    }

    #[test]
    fn strings_unescape_as_python_reads_them() {
        let v = from_str(r#""a\"b\\c\/d\né😀é""#).unwrap();
        assert_eq!(v.as_str(), Some("a\"b\\c/d\n\u{e9}\u{1f600}\u{e9}"));
        for bad in [
            r#""\ud800""#,
            r#""\udc00x""#,
            r#""\u+041""#,
            r#""\u-041""#,
            r#""\u 041""#,
            r#""\u004""#,
            "\"a\u{1}\"",
            r#""\x""#,
            "01",
            "1.",
            "-",
            "1e",
            "[1,]",
            "{}x",
        ] {
            assert!(from_str(bad).is_err(), "{bad}");
        }
        assert!(from_str(&"[".repeat(129)).is_err());
    }

    #[test]
    fn a_hosts_serde_json_value_is_read_in_the_order_it_writes() {
        let host = serde_json::json!({"model": "m", "max_tokens": 64});
        let v = Value::from(&host);
        let written = serde_json::to_string(&host).unwrap();
        let keys: Vec<&String> = v.as_object().unwrap().keys().collect();
        let first = if written.find("\"max_tokens\"") < written.find("\"model\"") {
            "max_tokens"
        } else {
            "model"
        };
        assert_eq!(keys[0], first);
    }
}
