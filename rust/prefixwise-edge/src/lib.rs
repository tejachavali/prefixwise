//! # prefixwise-edge
//!
//! The Prefixwise edge, in-process, for gateways written in Rust: it fingerprints the request a gateway sent to an
//! LLM provider (hashes of its blocks, never the text) and builds the turn record the Python edge builds for the
//! same request, byte for byte, and sends it to a Prefixwise collector in the background. See the crate README
//! for what is ported and what is not.

mod blocks;
mod edge;
mod facts;
mod fingerprint;
mod handle;
pub mod json;
#[cfg(feature = "tower")]
pub mod layer;
mod masks;
mod prefixes;
mod py;
mod pyjson;
mod record;
mod sender;
mod stream;

pub use blocks::{extract_blocks, Api, Provider};
pub use edge::{random_uuid, unix_seconds, Recorder, Request, Response, Turn, DEFAULT_EDGE};
pub use facts::Facts;
pub use fingerprint::{BlockFingerprint, Fingerprinter, SegmentSalt};
pub use handle::{Edge, Limits, StartError, BUILD_QUEUE};
pub use record::{TurnRecord, RECORD_VERSION};
pub use sender::{NoRuntime, Sender, SenderConfig, SenderStats, INGEST_PATH};
pub use stream::StreamReader;

/// Every block of a request, fingerprinted: what the edge records for its prompt.
pub fn fingerprint_request(
    fingerprinter: &Fingerprinter,
    provider: Provider,
    body: &json::Value,
) -> Vec<BlockFingerprint> {
    fingerprinter.fingerprint_blocks(&extract_blocks(body, provider))
}
