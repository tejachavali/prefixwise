"""Whose fix is it? The runner's log of a run, chained turn by turn to the patch that gets scored.

Tests passing says a patch is right, not that the model wrote it: a recorded answer handed in as the
model's passes them too, and a label or a hash that comes with the patch is the submitter's word. So the
runner (the process that calls the model, outside the agent's sandbox) keeps a log as the run goes, and
`grade.py --provenance` scores a patch only when that log accounts for it.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import multiprocessing
import os
import secrets
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor


def _mac(key: bytes, record: dict) -> str:
    if len(key) < 32:
        raise ValueError("the runner's key must be at least 32 bytes")
    return hmac.new(key, json.dumps(record, sort_keys=True, separators=(",", ":")).encode(),
                    hashlib.sha256).hexdigest()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Chain:
    """The log of one run, written by the runner to the text stream `out`, one JSON line at a time.

    `run` names it: {"run_id", "instance_id", "base_commit"}."""

    def __init__(self, out, key: bytes, run: dict):
        self._out, self._key, self._prev = out, key, ""
        self._append(kind="run", run=run)

    def _append(self, **record) -> None:
        record["prev"] = self._prev
        self._prev = _mac(self._key, record)
        self._out.write(json.dumps({**record, "mac": self._prev}) + "\n")
        self._out.flush()

    def turn(self, completion: bytes, edits: bytes) -> None:
        """One model turn: the completion as it was received (only its hash is kept), and what the turn
        changed in the repository, as a `git diff --binary` against the state before it (b"" for nothing),
        with git's default a/ and b/ prefixes and no colour, whatever the runner's git config says."""
        self._append(kind="turn", completion_sha256=_sha256(completion), edits=base64.b64encode(edits).decode())

    def seal(self, patch: bytes) -> None:
        """The end of the run: the whole change against the base commit, as it will be graded."""
        self._append(kind="end", patch_sha256=_sha256(patch))


class Rejected(Exception):
    """The log does not account for the patch; the message says why."""


def verify(text: str, key: bytes, run: dict, patch: bytes) -> list[bytes]:
    """Each turn's edits, from a log the holder of `key` wrote for this run and sealed with this patch."""
    records, prev = [], ""
    for n, line in enumerate(text.splitlines(), 1):
        try:
            record = json.loads(line)
            mac = str(record.pop("mac"))
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            raise Rejected(f"line {n} is not a record") from None
        if not hmac.compare_digest(mac.encode(errors="replace"), _mac(key, record).encode()):
            raise Rejected(f"line {n} was not written by the runner, or was changed since")
        if record["prev"] != prev:
            raise Rejected(f"line {n} does not follow the line before it")
        records.append(record)
        prev = mac
    if not records:
        raise Rejected("no log from the runner")
    if records[0]["run"] != run:
        raise Rejected("the log is of another run")
    if records[-1]["kind"] != "end":
        raise Rejected("the log stops before the end of the run")
    if records[-1]["patch_sha256"] != _sha256(patch):
        raise Rejected("the patch is not the one the run ended with")
    return [base64.b64decode(r["edits"]) for r in records if r["kind"] == "turn"]


def replay(edits: list[bytes], patch: bytes, base: str, testbed: str) -> None:
    """The turns' edits, applied in order to the base commit, must give the very tree the patch gives there.
    In an index of its own: the checkout and its index stay as they are."""
    def tree(diffs: list[bytes]) -> bytes:
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "GIT_INDEX_FILE": os.path.join(tmp, "index")}

            def git(*args: str, stdin: bytes = b"") -> bytes:
                # safe.directory: as in grade.py, the checkout may be another user's
                r = subprocess.run(["git", "-c", f"safe.directory={testbed}", "-C", testbed, *args], input=stdin,
                                   env=env, capture_output=True, timeout=120, check=False)
                if r.returncode != 0:
                    why = " ".join(r.stderr.decode(errors="replace").split())  # grade.py's verdict is one line
                    raise Rejected(f"git {args[0]} failed: {why[-300:]}")
                return r.stdout

            git("read-tree", base)
            for diff in diffs:
                if diff.strip():
                    git("apply", "--cached", "--whitespace=nowarn", "-", stdin=diff)
            return git("write-tree")

    if tree(edits) != tree([patch]):
        raise Rejected("the recorded turns do not add up to the patch")


def negative_control(key: bytes, run: dict, patch: bytes) -> None:
    """Fabricate a log for this very run and patch, right in everything but the key, and see it rejected.
    A check that lets it through cannot tell a forgery from a run, so nothing may be scored with it."""
    out, own_key = io.StringIO(), secrets.token_bytes(32)
    forged = Chain(out, own_key, run)
    forged.turn(b"fabricated", patch)
    forged.seal(patch)
    verify(out.getvalue(), own_key, run, patch)  # sound under its own key: only the runner's key gives it away
    try:
        verify(out.getvalue(), key, run, patch)
    except Rejected:
        return
    raise RuntimeError("negative control failed: a fabricated chain was accepted, so nothing is scored")


def check(text: str, key: bytes, run: dict, patch: bytes, testbed: str) -> str | None:
    """Why the patch may not be scored, or None when the runner's log accounts for it."""
    negative_control(key, run, patch)
    try:
        replay(verify(text, key, run, patch), patch, run["base_commit"], testbed)
    except Rejected as exc:
        return str(exc)
    return None


def _check_piped(text: str, key_pipe: str, *args) -> str | None:
    with open(key_pipe, "rb") as f:
        return check(text, f.read(), *args)


def check_apart(text: str, key_pipe: str, run: dict, patch: bytes, testbed: str) -> str | None:
    """`check`, with the key read from a pipe by a child process that has ended when this returns. The caller goes on
    to run the patch's code as its own user, root in a container, and that code may be able to read the caller's
    memory, where a key can stay even once freed."""
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("fork")) as child:
        return child.submit(_check_piped, text, key_pipe, run, patch, testbed).result()
