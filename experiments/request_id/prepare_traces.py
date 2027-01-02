from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

DATASET = "nvidia/Open-SWE-Traces"
REVISION = "ff9795fd83e47a856aacbbe8c3775ba5ec3100c8"
CALLS = 8


class Skip(ValueError):
    """A non-sensitive reason for excluding one trajectory."""


def encode(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def message(msg):
    role = msg["role"]
    body = msg.get("content")
    if body is None:
        body = ""
    if not isinstance(body, str):
        raise Skip("non_text_content")
    if role == "assistant" and msg.get("tool_calls"):
        calls = msg["tool_calls"]
        if not isinstance(calls, list) or not all(isinstance(x, dict) for x in calls):
            raise Skip("invalid_tool_calls")
        body += "\n[Recorded tool calls]\n" + encode(calls)
    elif role == "tool":
        role, body = "user", "[Recorded tool result]\n" + body
    if not body.strip():
        raise Skip("empty_message")
    return {"role": role, "content": body}


def conversation(row):
    """Return the prefixes strictly *before* assistant messages 1 through 8."""
    if not isinstance(row, dict):
        raise Skip("bad_record")
    key, messages = row.get("trajectory_id"), row.get("messages")
    if not isinstance(key, str) or not key.strip():
        raise Skip("missing_trajectory_id")
    if not isinstance(messages, list):
        raise Skip("missing_messages")
    digest = hashlib.sha256((DATASET + "\0" + key).encode()).hexdigest()
    turns, history = [], []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in (
            "system",
            "user",
            "assistant",
            "tool",
        ):
            raise Skip("unknown_message")
        if msg["role"] == "assistant":
            if not history or history[-1]["role"] != "user":
                raise Skip("missing_user_or_observation")
            turns.append({"messages": history.copy()})
            if len(turns) == CALLS:
                return {"id": "swe-" + digest[:24], "turns": turns}
        history.append(message(msg))
    raise Skip("fewer_than_eight_calls")


def local_rows(path):
    """Read a local dataset shard without importing model code."""
    if path.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise SystemExit("Parquet input requires pyarrow.") from exc
        with pq.ParquetFile(path) as shard:
            for group in shard.iter_batches(
                batch_size=16, columns=["trajectory_id", "messages"]
            ):
                yield from group.to_pylist()
    elif path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    yield None
    else:
        raise SystemExit("Supply a .parquet or .jsonl file.")


def pilot_rows(count, offset, revision):
    """Get a bounded public sample. Reject drift and partial response windows."""
    for start in range(offset, offset + count, 10):
        size = min(10, offset + count - start)
        query = urlencode(
            {
                "dataset": DATASET,
                "config": "v2.0",
                "split": "sweagent",
                "offset": start,
                "length": size,
            }
        )
        with urlopen(
            "https://datasets-server.huggingface.co/rows?" + query, timeout=60
        ) as response:
            if response.headers.get("x-revision") != revision:
                raise SystemExit(
                    "Dataset revision mismatch. See experiments/request_id/README.md "
                    "for the pinned inputs."
                )
            items = json.load(response)["rows"]
        if [item["row_idx"] for item in items] != list(range(start, start + size)):
            raise SystemExit("Incomplete dataset page. No sample written.")
        for item in items:
            yield None if item["truncated_cells"] else item["row"]


def write_sample(rows, out, provenance, limit=None):
    manifest = out.with_suffix(out.suffix + ".manifest.json")
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tally, seen, digest = Counter(), set(), hashlib.sha256()
    created = []
    try:

        def exclusive(path):
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            created.append(path)
            return os.fdopen(fd, "wb")

        with exclusive(out) as stream:
            for row in rows:
                tally["rows_read"] += 1
                try:
                    if row is None:
                        raise Skip("truncated_or_invalid_json")
                    record = conversation(row)
                    if record["id"] in seen:
                        raise Skip("duplicate_trajectory")
                    line = (encode(record) + "\n").encode()
                except Skip as exc:
                    tally["skip_" + str(exc)] += 1
                    continue
                seen.add(record["id"])
                stream.write(line)
                digest.update(line)
                tally["included"] += 1
                if limit and len(seen) >= limit:
                    break
        if not seen:
            raise SystemExit("No eligible trajectories. " + encode(dict(tally)))
        report = {
            "source": provenance,
            "counts": dict(tally),
            "calls_per_trajectory": CALLS,
            "format_version": 1,
            "output_sha256": digest.hexdigest(),
        }
        with exclusive(manifest) as meta:
            meta.write((encode(report) + "\n").encode())
        return report
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, nargs="?", help="Local Parquet or JSONL shard"
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="New private JSONL file"
    )
    parser.add_argument(
        "--pilot", type=int, help="Fetch N public sweagent rows (1 to 100)"
    )
    parser.add_argument("--offset", type=int, default=0, help="First row for --pilot")
    parser.add_argument(
        "--revision", default=REVISION, help="Expected HF revision for --pilot"
    )
    parser.add_argument("--limit", type=int, help="Stop after N eligible trajectories")
    args = parser.parse_args()
    if (args.source is None) == (args.pilot is None):
        parser.error("Use either a local shard or --pilot N.")
    if args.limit is not None and args.limit < 1:
        parser.error("Use a positive --limit.")
    if args.pilot is not None:
        if not (1 <= args.pilot <= 100 and args.offset >= 0):
            parser.error("Use a pilot size from 1 to 100 and non-negative --offset.")
        provenance = {
            "dataset": DATASET,
            "config": "v2.0",
            "split": "sweagent",
            "revision": args.revision,
            "offset": args.offset,
            "requested_rows": args.pilot,
        }
        rows = pilot_rows(args.pilot, args.offset, args.revision)
    else:
        if args.offset or args.revision != REVISION:
            parser.error("--offset and --revision only apply to --pilot.")
        with args.source.open("rb") as f:
            checksum = hashlib.sha256()
            for chunk in iter(lambda: f.read(1 << 20), b""):
                checksum.update(chunk)
            provenance = {"input_sha256": checksum.hexdigest()}
        rows = local_rows(args.source)
    report = write_sample(
        rows, args.out, dict(provenance, limit=args.limit), args.limit
    )
    print(encode(report))


if __name__ == "__main__":
    main()
