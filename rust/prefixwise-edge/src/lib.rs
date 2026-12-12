//! # prefixwise-edge
//!
//! The Prefixwise edge, in-process, for gateways written in Rust: it fingerprints the request a gateway sent to an
//! LLM provider (hashes of its blocks, never the text), as the Python edge does, byte for byte. See the crate
//! README for what is ported and what is not.

mod blocks;
// (The request facts, which come with the turn record in the next change, use the rest of these.)
#[allow(dead_code)]
mod fingerprint;
#[allow(dead_code)]
mod masks;
mod py;
#[allow(dead_code)]
mod pyjson;

pub use blocks::{extract_blocks, Api, Provider};
pub use fingerprint::{BlockFingerprint, Fingerprinter, SegmentSalt};

/// Every block of a request, fingerprinted: what the edge records for its prompt.
pub fn fingerprint_request(
    fingerprinter: &Fingerprinter,
    provider: Provider,
    body: &serde_json::Value,
) -> Vec<BlockFingerprint> {
    fingerprinter.fingerprint_blocks(&extract_blocks(body, provider))
}
