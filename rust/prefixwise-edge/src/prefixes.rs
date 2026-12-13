//! What the edge remembers across requests, for the facts one turn's record holds about the others
//! (proxy.PrefixwiseProxy's prefix_inflight, prefix_done and prefix_seen, set in prepare, response_started and
//! _release_prefix): the requests with the same prefix still waiting for their first byte, the last request of
//! each prefix that wrote it to the cache, and the last request of each prefix with its volatile values masked.
//!
//! Every map is keyed by a hash of the prefix and holds at most [`MAX_PREFIXES`] entries, the least recently stored
//! going first (collector._SessionMap: reading does not refresh an entry).

use std::collections::{BTreeMap, HashMap};

use crate::facts::Facts;

/// Entries each map keeps (collector.MAX_SESSIONS).
pub const MAX_PREFIXES: usize = 10_000;
/// A request still in flight after this many seconds is forgotten when the next request with its prefix is sent
/// (it never completed, or its completion was not recorded).
const STALE_SECONDS: f64 = 60.0;

/// A map that keeps the `limit` most recently stored keys.
#[derive(Debug)]
pub(crate) struct Recent<V> {
    limit: usize,
    next: u64,
    items: HashMap<String, (u64, V)>,
    order: BTreeMap<u64, String>,
}

impl<V> Default for Recent<V> {
    fn default() -> Recent<V> {
        Recent::new(MAX_PREFIXES)
    }
}

impl<V> Recent<V> {
    pub(crate) fn new(limit: usize) -> Recent<V> {
        Recent {
            limit,
            next: 0,
            items: HashMap::new(),
            order: BTreeMap::new(),
        }
    }

    pub(crate) fn get(&self, key: &str) -> Option<&V> {
        self.items.get(key).map(|(_, v)| v)
    }

    fn get_mut(&mut self, key: &str) -> Option<&mut V> {
        self.items.get_mut(key).map(|(_, v)| v)
    }

    pub(crate) fn insert(&mut self, key: String, value: V) {
        self.push(key, value);
    }

    /// `insert`, giving back what it let go: the value it replaced, and those evicted.
    pub(crate) fn push(&mut self, key: String, value: V) -> Vec<V> {
        let mut gone = Vec::new();
        let seq = self.next;
        self.next += 1;
        if let Some((old, v)) = self.items.insert(key.clone(), (seq, value)) {
            self.order.remove(&old);
            gone.push(v);
        }
        self.order.insert(seq, key);
        while self.items.len() > self.limit {
            match self.order.pop_first() {
                Some((_, oldest)) => {
                    if let Some((_, v)) = self.items.remove(&oldest) {
                        gone.push(v);
                    }
                }
                None => break,
            }
        }
        gone
    }

    pub(crate) fn remove(&mut self, key: &str) -> Option<V> {
        let (seq, v) = self.items.remove(key)?;
        self.order.remove(&seq);
        Some(v)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }
}

/// The last request of a prefix that wrote it: when it was sent, its session, where its write inside tools and
/// system ended.
#[derive(Clone, Debug)]
struct Done {
    sent: f64,
    session: String,
    write_pos: i64,
}

/// The last request of a masked prefix: when it was sent, its session, its exact prefix and its prefix with only
/// dates (or only ids) masked, and whether it wrote tools and system to the cache.
#[derive(Clone, Debug)]
struct Seen {
    sent: f64,
    session: String,
    canonical: Option<String>,
    masked_time: Option<String>,
    masked_id: Option<String>,
    wrote: bool,
}

#[derive(Debug, Default)]
pub(crate) struct Prefixes {
    inflight: Recent<HashMap<String, f64>>,
    done: Recent<Done>,
    seen: Recent<Seen>,
}

impl Prefixes {
    /// The request is sent (prepare): sets this turn's facts about the others, and counts it in flight.
    pub(crate) fn sent(&mut self, facts: &mut Facts, request_id: &str, session: &str, sent: f64) {
        let Some(key) = facts.prefix_key.clone().filter(|k| !k.is_empty()) else {
            return;
        };
        if self.inflight.get(&key).is_none() {
            self.inflight.insert(key.clone(), HashMap::new());
        }
        if let Some(flying) = self.inflight.get_mut(&key) {
            flying.retain(|_, t| sent - *t <= STALE_SECONDS);
            // Only what was sent before this request bears on it (a turn recorded late is not "another request,
            // earlier" for the ones sent after it).
            // (never the request itself: a turn whose `sent` was forgotten is told again when it is built)
            let before = flying
                .iter()
                .filter(|(rid, t)| rid.as_str() != request_id && **t <= sent)
                .map(|(_, t)| *t)
                .fold(None, |m: Option<f64>, t| Some(m.map_or(t, |m| m.max(t))));
            if let Some(latest) = before {
                facts.fanout_age = Some(sent - latest);
            }
            flying.insert(request_id.to_string(), sent);
        }
        if let Some(done) = self.done.get(&key) {
            if done.session != session && done.sent <= sent {
                facts.shared_age = Some(sent - done.sent);
                facts.shared_write_pos = Some(done.write_pos);
            }
        }
        let seen = facts
            .prefix_key_masked
            .as_deref()
            .filter(|k| !k.is_empty())
            .and_then(|k| self.seen.get(k));
        if let Some(seen) = seen {
            if seen.session != session
                && seen.canonical != facts.prefix_key_canonical
                && seen.sent <= sent
            {
                facts.volatile_shared_age = Some(sent - seen.sent);
                facts.volatile_shared_wrote = seen.wrote;
                facts.volatile_shared_kind = Some(
                    if seen.masked_time == facts.prefix_key_masked_time {
                        "date"
                    } else if seen.masked_id == facts.prefix_key_masked_id {
                        "id"
                    } else {
                        "mixed"
                    }
                    .to_string(),
                );
            }
        }
    }

    /// The provider began answering (response_started): the request's prefill is done, so it is no longer one
    /// that others wait on.
    pub(crate) fn started(&mut self, prefix_key: Option<&str>, request_id: &str) {
        if let Some(flying) = prefix_key.and_then(|k| self.inflight.get_mut(k)) {
            flying.remove(request_id);
        }
    }

    /// The turn is over (_release_prefix): no longer in flight; and when it succeeded (`done_session`), its
    /// prefix is what other sessions may find cached.
    pub(crate) fn released(&mut self, facts: &Facts, request_id: &str, done_session: Option<&str>) {
        let Some(key) = facts.prefix_key.as_deref().filter(|k| !k.is_empty()) else {
            return;
        };
        self.started(Some(key), request_id);
        let Some(session) = done_session else {
            return;
        };
        // Writes happen only at breakpoints: others can reuse this request's entry for tools and system only if it
        // wrote one ending there.
        let inside = facts
            .breakpoints
            .iter()
            .copied()
            .filter(|b| *b < facts.sys_end)
            .max();
        let sent = facts.sent_at.unwrap_or(0.0);
        // (the latest sent is kept: a turn recorded late does not move them back in time)
        if let Some(pos) = inside.filter(|_| facts.cache_write > 0) {
            if self.done.get(key).is_none_or(|d| d.sent <= sent) {
                self.done.insert(
                    key.to_string(),
                    Done {
                        sent,
                        session: session.to_string(),
                        write_pos: pos,
                    },
                );
            }
        }
        if let Some(masked) = facts.prefix_key_masked.as_deref().filter(|k| !k.is_empty()) {
            if self.seen.get(masked).is_none_or(|s| s.sent <= sent) {
                self.seen.insert(
                    masked.to_string(),
                    Seen {
                        sent,
                        session: session.to_string(),
                        canonical: facts.prefix_key_canonical.clone(),
                        masked_time: facts.prefix_key_masked_time.clone(),
                        masked_id: facts.prefix_key_masked_id.clone(),
                        wrote: facts.cache_write > 0 && inside.is_some(),
                    },
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_told_twice_is_not_its_own_fanout() {
        let mut p = Prefixes::default();
        let mut facts = Facts {
            prefix_key: Some("k".into()),
            ..Facts::default()
        };
        p.sent(&mut facts.clone(), "r1", "s", 10.0);
        p.sent(&mut facts, "r1", "s", 12.0);
        assert_eq!(facts.fanout_age, None);
        let mut other = Facts {
            prefix_key: Some("k".into()),
            ..Facts::default()
        };
        p.sent(&mut other, "r2", "s2", 13.0);
        assert_eq!(other.fanout_age, Some(1.0));
    }

    #[test]
    fn the_least_recently_stored_key_goes_first() {
        let mut m = Recent::new(2);
        m.insert("a".into(), 1);
        m.insert("b".into(), 2);
        assert_eq!(m.get("a"), Some(&1)); // (reading does not refresh it)
        m.insert("c".into(), 3);
        assert_eq!((m.get("a"), m.len()), (None, 2));
        m.insert("b".into(), 4); // storing again does
        m.insert("d".into(), 5);
        assert_eq!((m.get("b"), m.get("c")), (Some(&4), None));
        assert_eq!(m.remove("b"), Some(4));
        assert_eq!(m.len(), 1);
    }
}
