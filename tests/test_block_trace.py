"""A block trace can show shared prefixes, not the cause of a miss. It never becomes a ledger."""

import json
import random

import pytest

from prefixwise.block_trace import MAX_BLOCKS, summarize, trace_entry
from prefixwise.cli import main
from prefixwise.gateway_import import read_log


def _row(at, ids, **extra):
    return {"timestamp": at, "input_length": 300, "output_length": 40, "hash_ids": ids, **extra}


def _run(tmp_path, monkeypatch, rows, *flags):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "trace.jsonl").write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows))
    return main(["import", "gateway", "--path", "trace.jsonl", *flags])


def test_shared_with_any_earlier_request_not_just_the_last(tmp_path, monkeypatch, capsys):
    rows = [_row(34, [7, 8, 4], cached_tokens=0), _row(12, [7, 8, 9]), _row(21, [7, 2, 4], cached_tokens=16),
            _row(35, [7, 8]), _row(36, [7, 8, 4, 1]), _row(37, [8, 8, 4])]
    assert _run(tmp_path, monkeypatch, rows, "--json") == 0
    out, err = capsys.readouterr()
    assert not err and "hash_ids" not in out and "cause" not in out
    stats = json.loads(out)
    assert stats["imported"] == 0 and stats["skipped"] == 0 and stats["requests"] == 6
    assert (stats["input_tokens"], stats["output_tokens"]) == (1800, 240)
    assert (stats["shared_blocks"], stats["blocks"]) == (8, 18)
    assert (stats["requests_with_cache_count"], stats["cached_tokens"]) == (2, 16)
    assert [(r["line"], r["shared_blocks"], r["cached_tokens"]) for r in stats["rows"]] == [
        (2, 0, None), (3, 1, 16), (1, 2, 0), (4, 2, None), (5, 3, None), (6, 0, None)]
    assert not list(tmp_path.glob("*.db*"))
    assert read_log("trace.jsonl") == ([], 6)  # no change to the replay reader


def test_same_timestamp_never_counts_as_earlier_and_duplicate_lines_have_no_request_id(tmp_path, monkeypatch, capsys):
    first = _row(0, ["private", "7"])
    rows = [first, first, _row(0.5, ["private", 7]), _row(1, ["private", "7"])]
    path = tmp_path / "prefixwise-gateway.db"
    path.write_bytes(b"unchanged")
    assert _run(tmp_path, monkeypatch, rows) == 0
    out = capsys.readouterr().out
    assert "4 requests" in out and "3 of 8 blocks" in out and "Cache reads unknown" in out
    assert "No ledger written" in out and "private" not in out and "avoidable" not in out
    assert path.read_bytes() == b"unchanged"


def test_trace_does_not_turn_missing_reads_into_a_zero(tmp_path, monkeypatch, capsys):
    for extra, expected in [({}, None), ({"cached_tokens": 0}, 0)]:
        assert _run(tmp_path, monkeypatch, [_row(1, [0], **extra)], "--json") == 0
        stats = json.loads(capsys.readouterr().out)
        assert stats["cached_tokens"] == expected
        assert stats["requests_with_cache_count"] == int(expected is not None)


def test_bad_lines_are_counted_never_used_as_history(tmp_path, monkeypatch, capsys):
    valid = _row(300, [0, 1, 2])
    bad = ["{", "[" * 2000, None, [], True, {"timestamp": 0, "hashes": [0]}]
    bad += [{k: v for k, v in valid.items() if k != field} for field in valid]
    for key, values in {
        "input_length": [True, -1, 2, 0, 10 ** 14, "100"], "output_length": [None, False, -1, 5.7],
        "timestamp": [True, float("nan"), -1, float("inf"), 10 ** 400, "2026-01-01"],
        "hash_ids": [[], None, [True], [2.0], [None], [dict()], [[]], [2 ** 64], [""], ["x" * 257], "abc"],
        "cached_tokens": [-1, 301, True, None, "5"],
    }.items():
        bad += [dict(valid, **{key: value}) for value in values]
    bad.append(_row(0, [0] * (MAX_BLOCKS + 1), input_length=MAX_BLOCKS + 1))
    assert _run(tmp_path, monkeypatch, [*bad, _row(301, [0, 1])], "--json") == 0
    out, err = capsys.readouterr()
    assert f"skipped {len(bad)} line(s)" in err and "hash_ids" in err
    result = json.loads(out)
    assert (result["requests"], result["skipped"], result["shared_blocks"]) == (1, len(bad), 0)
    assert _run(tmp_path, monkeypatch, bad) == 1
    assert "no usable requests" in capsys.readouterr().err


@pytest.mark.parametrize("flags", [("--since", "24h"), ("--prices", "file"), ("--ledger", "db"),
                                   ("--engine", "vllm"), ("--append",)])
def test_ledger_options_are_not_silently_ignored(tmp_path, monkeypatch, capsys, flags):
    assert _run(tmp_path, monkeypatch, [_row(7, [0])], *flags) == 1
    assert "read-only" in capsys.readouterr().err and not (tmp_path / "db").exists()


def test_replay_wins_in_a_mixed_file(tmp_path, monkeypatch, capsys):
    full = {"start_time": 1800000000, "request": {"model": "demo", "messages": [{"role": "user", "content": "Hi"}]},
            "response": {"usage": {"prompt_tokens": 12, "completion_tokens": 3}}}
    assert _run(tmp_path, monkeypatch, [_row(1, [2]), full], "--json") == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["imported"] == 1 and "skipped 1" in err and "shared_blocks" not in out
    assert (tmp_path / "prefixwise-gateway.db").exists()


@pytest.mark.parametrize("include_full", [False, True])
def test_usage_import_takes_precedence_over_traces(tmp_path, monkeypatch, capsys, include_full):
    rows = [_row(1, [3, 5]), {"startTime": 1800000000, "model": "demo", "prompt_tokens": 41}, _row(2, [3, 9])]
    if include_full:
        rows.append({"start_time": 1800000010, "request": {"model": "demo", "messages": []},
                     "response": {"usage": {"prompt_tokens": 7, "completion_tokens": 2}}})
    assert _run(tmp_path, monkeypatch, rows, "--json") == 0
    out, err = capsys.readouterr()
    assert "2 block trace line(s)" in err and "separate file" in err
    stats = json.loads(out)
    assert stats["usage_only"] == 1 and stats["imported"] == 1 + include_full and "shared_blocks" not in stats
    assert main(["report", "--ledger", "prefixwise-gateway.db", "--json"]) == 0
    f = json.loads(capsys.readouterr().out)["findings"]
    assert f["usage_only"] == 1 and not f["waste"] and f["summary"]["prompt_tokens"] == 41 + 7 * include_full


def test_matches_pairwise_comparison():
    rng = random.Random(13)
    requests = [_row(rng.randrange(25), [rng.randrange(4) for _ in range(rng.randrange(1, 10))]) for _ in range(150)]
    stats = summarize([trace_entry(r, i) for i, r in enumerate(requests)], 0)
    for row in stats["rows"]:
        current = requests[row["line"]]
        ids = current["hash_ids"]
        earlier = [e["hash_ids"] for e in requests if e["timestamp"] < current["timestamp"]]
        assert row["shared_blocks"] == max((n for n in range(len(ids) + 1) if any(
            other[:n] == ids[:n] for other in earlier)), default=0)


def test_only_compare_like_scopes_and_block_sizes(tmp_path, monkeypatch, capsys):
    scopes = [{}, {"scope": "hidden"}, {"scope": "other"}, {"scope": "hidden", "block_size": 16},
              {"scope": "hidden", "block_size": 32}, {"block_size": 16}]
    rows = [_row(t, [1, 2], **fields) for t, fields in enumerate(scopes * 2)]
    assert _run(tmp_path, monkeypatch, rows, "--json") == 0
    out = capsys.readouterr().out
    assert "hidden" not in out
    assert [r["shared_blocks"] for r in json.loads(out)["rows"]] == [0] * 6 + [2] * 6


def test_incomplete_or_inconsistent_metadata_never_seeds_a_match(tmp_path, monkeypatch, capsys):
    bad = [_row(0, [1, 2], **{key: value}) for key, values in {
        "scope": [None, "", [], 0], "block_size": [0, None, False, -1, 300, 1.5],
        "complete": [0, 1, None, False, "true"],
    }.items() for value in values]
    bad.append(_row(0, [1, 2], complete=True, block_size=16))
    assert _run(tmp_path, monkeypatch, [*bad, _row(1, [1, 2], complete=True, block_size=256)], "--json") == 0
    stats = json.loads(capsys.readouterr().out)
    assert (stats["skipped"], stats["requests"], stats["shared_blocks"]) == (len(bad), 1, 0)


def test_longest_allowed_prefix_needs_no_recursion(tmp_path, monkeypatch, capsys):
    rows = [_row(t, [0] * MAX_BLOCKS, input_length=MAX_BLOCKS) for t in (2, 1)]
    assert _run(tmp_path, monkeypatch, rows, "--json") == 0
    stats = json.loads(capsys.readouterr().out)
    assert (stats["blocks"], stats["shared_blocks"]) == (2 * MAX_BLOCKS, MAX_BLOCKS)


def test_directory_is_not_one_trace(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for i in (1, 2):
        (tmp_path / f"{i}.jsonl").write_text(json.dumps(_row(i, [1, 2])))
    assert main(["import", "gateway", "--path", ".", "--json"]) == 1
    assert "no usable requests" in capsys.readouterr().err
    assert not list(tmp_path.glob("*.db*"))
