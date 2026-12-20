"""Eviction blame from a recorded KV-event stream (`prefixwise record-kv`, `prefixwise evictions`).

Found on the AgentX pressure runs (SGLang 0.5.23, 200K KV tokens, 2026-12-20): with attribution right the
report said "no avoidable waste", yet 87% of prefill computed again blocks the engine had evicted, and those
blocks were needed again a median 47 s later. This says who evicted whom, how soon it was needed again,
and what an offload tier would have caught."""

import base64
import gzip
import json
import threading
import time

import pytest

msgspec = pytest.importorskip("msgspec")  # pip install 'prefixwise[engines]'
zmq = pytest.importorskip("zmq")

from prefixwise.cli import main
from prefixwise.evictions import advice, analyze, read_recording, record, render

ENC = msgspec.msgpack.Encoder()


def stored(hashes, session, size=16, parent=None):
    return {"type": "BlockStored", "block_hashes": hashes, "parent_block_hash": parent, "token_ids": [7] * size * len(hashes),
            "block_size": size, "medium": "GPU", "session_id": session}


def removed(hashes):
    return {"type": "BlockRemoved", "block_hashes": hashes, "medium": "GPU"}


# Worked by hand. 16-token blocks.
#  t=0   a stores 1,2,3              computed 48
#  t=1   1,2,3 removed, then b stores 4,5: b evicted a's 48 tokens          computed 80
#  t=11  a stores 1,2,3 again: needed again 10 s after removal, 48 recomputed   computed 128
#  t=12  4,5 removed, then a stores 6: a evicted b's 32 tokens             computed 144
#  t=12  a CPU-tier store (offload): not GPU, not counted
STREAM = [(0.0, stored([1, 2, 3], "a")),
          (1.0, removed([1, 2, 3])), (1.0, stored([4, 5], "b")),
          (11.0, stored([1, 2, 3], "a")),
          (12.0, removed([4, 5])), (12.0, stored([6], "a")),
          (12.0, {**stored([9], "a"), "medium": "CPU"})]


def test_who_evicted_whom_and_how_soon_it_was_needed_again():
    r = analyze(STREAM, holds=(5, 30))
    assert r["computed_tokens"] == 144
    assert r["removed_tokens"] == 80
    assert r["recomputed_tokens"] == 48 and r["recomputed_share"] == pytest.approx(48 / 144)
    assert r["reuse_seconds"] == {"p10": 10.0, "p50": 10.0, "p90": 10.0}
    assert r["evictors"] == [("b", 48), ("a", 32)]
    assert r["shared_share"] is None                    # this engine reports only new blocks: sharing not measurable
    # an offload tier holding evicted blocks for T seconds: 80 tokens removed over 12 s
    assert r["holds"] == [{"seconds": 5, "caught_tokens": 0, "caught_share": 0.0, "space_tokens": 33},
                          {"seconds": 30, "caught_tokens": 48, "caught_share": 1.0, "space_tokens": 200}]


def test_a_block_two_sessions_stored_is_shared():
    r = analyze([(0.0, stored([1], "a")), (1.0, stored([1], "b")), (2.0, removed([1])), (2.0, stored([2], "c"))])
    assert r["shared_share"] == 1.0


def batch(ts, *events):
    return ENC.encode([ts, list(events)])


def write_recording(path, batches, gz=False):
    lines = [json.dumps({"t": ts, "frames": [base64.b64encode(f).decode() for f in [b"", (i).to_bytes(8, "big"), payload]]})
             for i, (ts, payload) in enumerate(batches)]
    data = ("\n".join(lines) + "\n").encode()
    path.write_bytes(gzip.compress(data) if gz else data)


def test_the_cli_reads_a_recording_and_recommends(tmp_path, capsys):
    rec = tmp_path / "kv.jsonl.gz"
    write_recording(rec, [(0.0, batch(0.0, stored([1, 2, 3], "a"))),
                          (1.0, batch(1.0, removed([1, 2, 3]), stored([4, 5], "b"))),
                          (11.0, batch(11.0, stored([1, 2, 3], "a"))),
                          (12.0, batch(12.0, removed([4, 5]), stored([6], "a")))], gz=True)
    assert [t for t, _ in read_recording(rec)] == [0.0, 1.0, 1.0, 11.0, 12.0, 12.0]
    assert main(["evictions", str(rec)]) == 0
    out = capsys.readouterr().out
    assert "144 prompt tokens computed" in out and "48 (33%)" in out and "computed again" in out
    assert "median 10 s" in out
    assert "b: 48 tokens evicted" in out
    assert "One session caused most evictions (b)" in out  # the recommendation: b did 48 of 80


def test_record_kv_writes_what_the_engine_publishes(tmp_path):
    pub = zmq.Context.instance().socket(zmq.PUB)
    port = pub.bind_to_random_port("tcp://127.0.0.1")
    out = tmp_path / "kv.jsonl"
    t = threading.Thread(target=record, args=(f"tcp://127.0.0.1:{port}", out), kwargs={"seconds": 2.0})
    t.start()
    try:
        end = time.time() + 1.5
        while time.time() < end:  # a SUB socket drops messages until its subscription has arrived
            pub.send_multipart([b"kv-events", (1).to_bytes(8, "big"), batch(time.time(), stored([1], "a"))])
            time.sleep(0.05)
    finally:
        t.join(5)
        pub.close(0)
    events = list(read_recording(out))  # (record() returns {"messages", "gaps"})
    assert events and events[0][1]["type"] == "BlockStored" and events[0][1]["session_id"] == "a"


# Review findings (2026-12-20), each from its concrete case.

def test_vllm_full_mode_reports_reused_blocks_which_are_not_computed():
    # Prefixwise asks vLLM for kv_cache_report_mode "full": a hit reports its reused blocks as stored too.
    r = analyze([(0.0, stored([1, 2, 3], "a")), (1.0, stored([1, 2, 3], "a")), (2.0, stored([1, 2, 3, 4], "b"))])
    assert r["computed_tokens"] == 64 and r["recomputed_tokens"] == 0
    assert r["shared_share"] is None                       # nothing evicted
    r = analyze([(0.0, stored([1], "a")), (1.0, stored([1], "b")), (2.0, removed([1])), (2.0, stored([2], "c"))])
    assert r["shared_share"] == 1.0                        # b's report shows it shares block 1


def test_shared_is_unknown_when_the_engine_reports_only_new_blocks():
    r = analyze([(0.0, stored([1], "a")), (2.0, removed([1])), (2.0, stored([2], "c"))])
    assert r["shared_share"] is None


def test_a_block_stored_before_the_recording_takes_the_size_seen():
    r = analyze([(0.0, stored([9], "x")), (1.0, removed([1, 2, 3])), (1.0, stored([4], "b")), (5.0, stored([1, 2, 3], "a"))])
    assert r["removed_tokens"] == 48 and r["recomputed_tokens"] == 48


def test_a_block_removed_twice_counts_once():
    r = analyze([(0.0, stored([1], "a")), (1.0, removed([1])), (2.0, removed([1])), (3.0, stored([1], "a"))])
    assert r["removed_tokens"] == 16 and r["reuse_seconds"]["p50"] == 2.0


def test_only_full_attention_groups_count():
    r = analyze([(0.0, stored([1], "a")), (0.0, {**stored([1], "a"), "group_idx": 1, "kv_cache_spec_kind": "sliding_window"})])
    assert r["computed_tokens"] == 16


def test_a_cleared_cache_is_a_removal_of_everything_and_counted():
    r = analyze([(0.0, stored([1, 2], "a")), (1.0, {"type": "AllBlocksCleared"}), (4.0, stored([1, 2], "a"))])
    assert r["clears"] == 1 and r["removed_tokens"] == 32 and r["recomputed_tokens"] == 32
    assert r["evictors"] == [("(cache cleared)", 32)]


def test_removals_no_store_followed_are_reported_uncharged():
    r = analyze([(0.0, stored([1], "a")), (1.0, removed([1]))])
    assert r["uncharged_tokens"] == 16 and r["evictors"] == []


def test_an_offload_tier_is_flagged_since_its_restores_look_like_stores():
    r = analyze(STREAM)
    assert r["offload_seen"] is True
    assert "offload tier" in render(r).split("\n")[0] or any("restore" in line for line in render(r).split("\n"))


def test_advice_never_recommends_a_tier_that_catches_little():
    r = analyze([(0.0, stored([1], "a")), (1.0, removed([1])), (1.0, stored([2], "b")), (2001.0, stored([1], "a")),
                 (2002.0, removed([2])), (2002.0, stored([3], "a"))])
    text = advice(r)
    assert "offload tier keeping" not in text and "add KV memory" in text
    r = analyze([(0.0, stored([1], "a")), (1.0, removed([1])), (1.0, stored([2], "a")), (5.0, stored([1], "a"))])
    assert "no session dominates" not in advice(r)         # one session only


def test_sessions_the_engine_did_not_name_are_said_so():
    r = analyze([(0.0, stored([1], None)), (1.0, removed([1])), (1.0, stored([2], None)), (5.0, stored([1], None))])
    assert "(no session id)" in render(r)


def test_a_page_size_is_read_from_token_ids_when_the_field_is_missing(tmp_path):
    rec = tmp_path / "kv.jsonl"
    ev = stored([1, 2], "a"); del ev["block_size"]
    write_recording(rec, [(0.0, batch(0.0, ev))])
    (t, e), = read_recording(rec)
    assert e["block_size"] == 16 and "token_ids" not in e
