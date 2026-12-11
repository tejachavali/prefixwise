# Edge conformance fixtures

Each file in `cases/` is one turn as an edge sees it (the request body sent to the provider, its headers, the
response, the clock, the per-install key and the segment salt) and what the Python edge built from it: the blocks it
extracted, their fingerprints, the request facts, the turn record (`TurnRecord.to_dict()`) and its wire bytes.

They are written by `python tools/edge_fixtures.py`, which runs the real edge code path (`PrefixwiseProxy.prepare`
then `finalize`, or `record_failure` for an error response). `tests/test_edge_fixtures.py` regenerates them in
memory and fails on any difference: a change to the Python edge that changes a record must commit the regenerated
files in the same pull request. Another edge is tested against them and must produce the same wire bytes for every
case.

The bodies are built by hand in the shapes the tests and the providers' documentation use; none is a captured prompt.
The key (`prefixwise-conformance-key`) and the credentials in the headers are test values.
