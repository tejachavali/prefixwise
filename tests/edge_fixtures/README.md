# Edge conformance fixtures

Each file in `cases/` is one turn as an edge sees it (the request body sent to the provider, its headers, the
response, the clock, the per-install key and the segment salt) and what the Python edge built from it: the blocks it
extracted, their fingerprints, the request facts, the turn record (`TurnRecord.to_dict()`) and its wire bytes.

They are written by `python tools/edge_fixtures.py`, which runs the real edge code path (`PrefixwiseProxy.prepare`
then `finalize`, or `record_failure` for an error response). `tests/test_edge_fixtures.py` regenerates them in
memory and fails on any difference: a change to the Python edge that changes a record must commit the regenerated
files in the same pull request. Another edge is tested against them and must produce the same wire bytes for every
case.

Each case is one turn alone, on a fresh edge. So what the edge measures itself, or learns from other requests, is
the same in every case and outside what the fixtures check: `overhead_ms` (the edge's own time) is null, and the
facts that need other requests in flight or other sessions' prefixes (`fanout_age`, `shared_age`,
`shared_write_pos`, `volatile_shared_*`) are null, as is a message thread's stored conversation (a `continue` request
is a thread this edge never saw).

The bodies are built by hand in the shapes the tests and the providers' documentation use; none is a captured prompt.
The key (`prefixwise-conformance-key`) and the credentials in the headers are test values.
