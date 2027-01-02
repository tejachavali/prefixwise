//! Block fingerprints (fingerprint.py): four hashes per block, never the text.
//!
//! - `raw`: over the bytes as sent (`json.dumps(value, ensure_ascii=False)`; a string block is its own UTF-8).
//! - `canonical`: over sorted-key, compact JSON, NFC-normalized; a tool's JSON Schema sets sorted.
//! - `masked`: over the canonical text with volatile values (dates, times, ids, numbers) masked.
//! - `unspaced`: over the canonical text with every whitespace character inside strings removed.
//!
//! With a per-install key every hash is an HMAC-SHA256 with it, else a SHA-256. A system or tool block of 2,048
//! canonical bytes or more also carries segment digests, keyed with a per-process salt that is never sent.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::json::{Map, Value};
use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;

use crate::masks;
use crate::pyjson::{self, Style};

pub(crate) fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 15) as usize] as char);
    }
    s
}

/// SHA-256 of `data`, or HMAC-SHA256 with `key` when there is one, in lower-case hex.
pub(crate) fn digest(data: &[u8], key: Option<&[u8]>) -> String {
    match key {
        Some(k) if !k.is_empty() => {
            let mut mac =
                Hmac::<Sha256>::new_from_slice(k).expect("HMAC takes a key of any length");
            mac.update(data);
            hex(&mac.finalize().into_bytes())
        }
        _ => hex(&Sha256::digest(data)),
    }
}

/// `fingerprint.RESUME_CUTS`: how many cuts of a resumed turn's newest assistant message are recorded.
pub const RESUME_CUTS: usize = 8;

/// One block's fingerprint, as `BlockFingerprint` holds it.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockFingerprint {
    pub role: String,
    pub index: usize,
    pub raw: String,
    pub canonical: String,
    pub masked: String,
    pub byte_length: usize,
    pub hmac: bool,
    /// Kinds of volatile value found ("date", "time", "id", "path", "number"), never the values.
    pub volatile: Vec<String>,
    /// A message thread's reply rebuilt from a response: never set by this edge (threads are not ported).
    pub rebuilt: bool,
    /// The rendered hash of an assistant message in a message-thread conversation; "" elsewhere.
    pub rendered: String,
    pub unspaced: String,
    /// Segment digests of a large system or tool block; "" for every other block.
    pub segments: String,
    /// Where the request's cache entry ends, when it ends inside this message (`proxy.breakpoint_head`): the
    /// identity of the message cut after its last marked block; "" for every other block.
    pub head: String,
    /// Anthropic Resumable Messages (`proxy.resumption_marks`, #428): the paused turn's assistant message of a
    /// request sent with a resumption token; false on every other block.
    pub paused: bool,
    /// The newest assistant message of a request that enables resumption: the identities of that message cut after
    /// each of its last `RESUME_CUTS` content blocks but the last, comma-separated; "" for every other block.
    pub cuts: String,
    /// A system block: where its first volatile value, first date or time and first id sit (`first_volatile`), as
    /// "any,date,id" in thousandths of its length; "" for every other block and a system block with none.
    pub first_at: String,
}

impl BlockFingerprint {
    /// `fingerprint.block_identity`: one digest of the raw, canonical and masked hashes together.
    pub fn identity(&self) -> String {
        hex(&Sha256::digest(
            format!("{}:{}:{}", self.raw, self.canonical, self.masked).as_bytes(),
        ))
    }
}

/// The segment salt: a random key per process, never sent; its id travels with the digests.
#[derive(Clone)]
pub struct SegmentSalt {
    pub key: Vec<u8>,
    pub id: String,
}

impl SegmentSalt {
    /// A fresh random salt. Its key comes from SipHash outputs under `RandomState`'s keys, which std seeds from the
    /// operating system's randomness once per process: unpredictable from outside the process, which is all a
    /// segment salt needs (it only keeps short lines' digests from being looked up in a dictionary), and no extra
    /// dependency. It is not a general-purpose source of key material.
    pub fn random() -> SegmentSalt {
        let mut bytes = Vec::with_capacity(40);
        while bytes.len() < 40 {
            use std::hash::{BuildHasher, Hasher};
            let mut h = std::collections::hash_map::RandomState::new().build_hasher();
            h.write_usize(bytes.len());
            bytes.extend_from_slice(&h.finish().to_le_bytes());
        }
        let key = Sha256::digest(&bytes[..32]).to_vec();
        SegmentSalt {
            key,
            id: hex(&bytes[32..40]),
        }
    }
}

impl std::fmt::Debug for SegmentSalt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SegmentSalt")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

pub const SEGMENT_MIN_BYTES: usize = 2048;
const SEGMENT_MAX: usize = 256;
const SEGMENT_MIN_GRAIN: usize = 64;
const SEGMENT_DIGEST_HEX: usize = 12;
const MASK_CACHE_ENTRIES: usize = 32768;

/// What masking a block's canonical text gives: (masked hash, volatile kinds, unspaced hash).
type Derived = (String, Vec<String>, String, String);

/// Per-install fingerprinter: the key, the segment salt, and a cache of masked hashes (an agent sends the same
/// system prompt and tools every turn, and masking is most of the cost).
#[derive(Clone)]
pub struct Fingerprinter {
    key: Option<Arc<Vec<u8>>>,
    salt: Arc<SegmentSalt>,
    cache: Arc<Mutex<HashMap<(String, bool), Derived>>>,
}

impl std::fmt::Debug for Fingerprinter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Fingerprinter")
            .field("keyed", &self.key.is_some())
            .field("salt", &self.salt)
            .finish()
    }
}

impl Fingerprinter {
    /// `hmac_key`: the per-install key (`PREFIXWISE_HMAC_KEY`); None or empty for plain SHA-256.
    pub fn new(hmac_key: Option<&[u8]>, salt: SegmentSalt) -> Fingerprinter {
        Fingerprinter {
            key: hmac_key
                .filter(|k| !k.is_empty())
                .map(|k| Arc::new(k.to_vec())),
            salt: Arc::new(salt),
            cache: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn key(&self) -> Option<&[u8]> {
        self.key.as_deref().map(|v| v.as_slice())
    }

    /// (masked hash, kinds of volatile value found, unspaced hash, first_at: "" unless `system`), memoised by
    /// canonical hash and `system`, as `Fingerprinter._derived` is.
    fn derived(&self, canon: &str, canon_hash: &str, system: bool) -> Derived {
        let memo = (canon_hash.to_string(), system);
        if let Some(hit) = self.cache.lock().ok().and_then(|c| c.get(&memo).cloned()) {
            return hit;
        }
        let (text, kinds) = masks::mask_volatiles_kinds_json(canon);
        let unspaced = masks::unspaced_text(canon);
        let first_at = if system && !kinds.is_empty() {
            let (any, date, id) = masks::first_volatile_json(canon, &text, &kinds);
            format!("{any},{date},{id}")
        } else {
            String::new()
        };
        let entry = (
            digest(text.as_bytes(), self.key()),
            kinds.into_iter().map(String::from).collect::<Vec<_>>(),
            if unspaced == canon {
                canon_hash.to_string()
            } else {
                digest(unspaced.as_bytes(), self.key())
            },
            first_at,
        );
        if let Ok(mut c) = self.cache.lock() {
            if c.len() >= MASK_CACHE_ENTRIES {
                c.clear(); // (bounded: the working set comes back on the next turn)
            }
            c.insert(memo, entry.clone());
        }
        entry
    }

    /// One block's fingerprint.
    pub fn fingerprint_block(&self, role: &str, index: usize, value: &Value) -> BlockFingerprint {
        let raw = raw_bytes(value);
        let canon = canonical_text(&if role == "tools" {
            schema_sets(value)
        } else {
            value.clone()
        });
        let canon_hash = digest(canon.as_bytes(), self.key());
        let (masked, kinds, unspaced, first_at) = self.derived(
            &canon,
            &canon_hash,
            matches!(role, "system" | "system_dynamic"),
        );
        let segments = if matches!(role, "system" | "system_dynamic" | "tools")
            && canon.len() >= SEGMENT_MIN_BYTES
        {
            block_segments(canon.as_bytes(), &self.salt)
        } else {
            String::new()
        };
        BlockFingerprint {
            role: role.to_string(),
            index,
            raw: digest(&raw, self.key()),
            canonical: canon_hash,
            masked,
            byte_length: raw.len(),
            hmac: self.key.is_some(),
            volatile: kinds,
            rebuilt: false,
            rendered: String::new(),
            unspaced,
            segments,
            head: String::new(),
            paused: false,
            cuts: String::new(),
            first_at,
        }
    }

    pub fn fingerprint_blocks(&self, blocks: &[(String, Value)]) -> Vec<BlockFingerprint> {
        blocks
            .iter()
            .enumerate()
            .map(|(i, (role, v))| self.fingerprint_block(role, i, v))
            .collect()
    }

    pub fn rendered_hash(&self, value: &Value) -> String {
        digest(rendered_bytes(value).as_bytes(), self.key())
    }
}

/// `canonical_bytes`, as text: sorted keys, compact, NFC.
pub fn canonical_text(value: &Value) -> String {
    pyjson::dumps(value, Style::CANONICAL).nfc().collect()
}

/// `raw_bytes`: a string is its own bytes, anything else `json.dumps(v, ensure_ascii=False)`.
pub fn raw_bytes(value: &Value) -> Vec<u8> {
    match value {
        Value::String(s) => s.as_bytes().to_vec(),
        v => pyjson::dumps(v, Style::RAW).into_bytes(),
    }
}

fn segment_ends(canon: &[u8], grain: usize) -> Vec<usize> {
    let mut ends = Vec::new();
    let (mut start, mut pos, n) = (0usize, 0usize, canon.len());
    while pos < n {
        let nl = canon[pos..]
            .windows(2)
            .position(|w| w == b"\\n")
            .map(|i| i + pos);
        let line_end = nl.map_or(n, |i| i + 2);
        while pos < line_end {
            let piece_end = line_end.min(pos + grain);
            if piece_end - start > grain {
                ends.push(pos);
                start = pos;
            }
            pos = piece_end;
        }
    }
    ends.push(n);
    if ends.len() > SEGMENT_MAX {
        ends.truncate(SEGMENT_MAX - 1);
        ends.push(n);
    }
    ends
}

/// `block_segments`: `salt id/grain/end.digest,...`.
pub fn block_segments(canon: &[u8], salt: &SegmentSalt) -> String {
    let mut grain = SEGMENT_MIN_GRAIN;
    while grain * SEGMENT_MAX < 2 * canon.len() {
        grain *= 2;
    }
    let mut out = Vec::new();
    let mut start = 0;
    for end in segment_ends(canon, grain) {
        let d = digest(&canon[start..end], Some(&salt.key));
        out.push(format!("{end}.{}", &d[..SEGMENT_DIGEST_HEX]));
        start = end;
    }
    format!("{}/{grain}/{}", salt.id, out.join(","))
}

const PAYLOAD_KEYS: [&str; 5] = [
    "input_schema",
    "parameters",
    "arguments",
    "json_schema",
    "schema",
];

fn is_payload(holder: &Map<String, Value>, key: &str) -> bool {
    PAYLOAD_KEYS.contains(&key)
        || (key == "input"
            && holder
                .get("type")
                .map(crate::py::str_of)
                .unwrap_or_default()
                .ends_with("tool_use"))
}

/// `cache_markers`: every cache marker (the dict values of `cache_control` keys where a marker can sit).
pub fn cache_markers<'a>(value: &'a Value, out: &mut Vec<&'a Map<String, Value>>) {
    match value {
        Value::Object(map) => {
            if let Some(Value::Object(cc)) = map.get("cache_control") {
                out.push(cc);
            }
            for (k, v) in map {
                if k != "cache_control" && !is_payload(map, k) {
                    cache_markers(v, out);
                }
            }
        }
        Value::Array(items) => items.iter().for_each(|v| cache_markers(v, out)),
        _ => {}
    }
}

/// `without_cache_markers`: the value with its markers removed (a `cache_control` inside a payload stays).
pub fn without_cache_markers(value: &Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.iter()
                .filter(|(k, _)| k.as_str() != "cache_control")
                .map(|(k, v)| {
                    (
                        k.clone(),
                        if is_payload(map, k) {
                            v.clone()
                        } else {
                            without_cache_markers(v)
                        },
                    )
                })
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(without_cache_markers).collect()),
        v => v.clone(),
    }
}

const SCHEMA_TYPES: [&str; 7] = [
    "array", "boolean", "integer", "null", "number", "object", "string",
];
const SCHEMA_LITERALS: [&str; 5] = ["default", "examples", "example", "const", "enum"];
const SCHEMA_NAME_MAPS: [&str; 5] = [
    "properties",
    "patternProperties",
    "$defs",
    "definitions",
    "dependentSchemas",
];

/// `schema_sets`: a tool definition with the JSON Schema arrays that are sets sorted (`required`, a `type` list).
pub fn schema_sets(value: &Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(items.iter().map(schema_sets).collect()),
        Value::Object(map) => {
            let is_schema = map.contains_key("properties")
                || map.get("type") == Some(&Value::String("object".into()));
            let mut out = Map::new();
            for (key, v) in map {
                let new = if SCHEMA_LITERALS.contains(&key.as_str()) {
                    v.clone()
                } else if SCHEMA_NAME_MAPS.contains(&key.as_str()) && v.is_object() {
                    let names = v.as_object().expect("object");
                    Value::Object(
                        names
                            .iter()
                            .map(|(n, s)| (n.clone(), schema_sets(s)))
                            .collect(),
                    )
                } else if (key == "required" && is_schema && all_strings(v, |_| true))
                    || (key == "type"
                        && v.as_array().is_some_and(|a| !a.is_empty())
                        && all_strings(v, |s| SCHEMA_TYPES.contains(&s)))
                {
                    sorted_strings(v)
                } else {
                    schema_sets(v)
                };
                out.insert(key.clone(), new);
            }
            Value::Object(out)
        }
        v => v.clone(),
    }
}

fn all_strings(v: &Value, ok: impl Fn(&str) -> bool) -> bool {
    v.as_array()
        .is_some_and(|a| a.iter().all(|x| x.as_str().is_some_and(&ok)))
}

fn sorted_strings(v: &Value) -> Value {
    let mut items: Vec<String> = v
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|x| x.as_str().map(String::from))
        .collect();
    items.sort();
    Value::Array(items.into_iter().map(Value::String).collect())
}

const TOOL_CALLS: [&str; 3] = ["tool_use", "server_tool_use", "mcp_tool_use"];
const AS_WRITTEN: &str = "\u{0}as-written";

/// `rendered_bytes`: a message as the provider renders it (keys sorted, a tool call's input as written).
pub fn rendered_bytes(value: &Value) -> String {
    fn walk(v: &Value) -> Value {
        match v {
            Value::Object(map) => Value::Object(
                map.iter()
                    .map(|(k, x)| {
                        let call = map
                            .get("type")
                            .and_then(Value::as_str)
                            .is_some_and(|t| TOOL_CALLS.contains(&t));
                        if k == "input" && call {
                            let mut inner = Map::new();
                            inner.insert(
                                AS_WRITTEN.into(),
                                Value::String(pyjson::dumps(x, Style::COMPACT)),
                            );
                            (k.clone(), Value::Object(inner))
                        } else {
                            (k.clone(), walk(x))
                        }
                    })
                    .collect(),
            ),
            Value::Array(items) => Value::Array(items.iter().map(walk).collect()),
            v => v.clone(),
        }
    }
    pyjson::dumps(&walk(value), Style::CANONICAL)
}
