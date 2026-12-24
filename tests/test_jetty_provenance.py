"""experiments/jetty/swebench/provenance.py: a fix is scored only when the runner's own log accounts for it.

Graded through `grade.py --provenance`, on a small repository with a bug: `double` is wrong
(FAIL_TO_PASS) and `half` is right (PASS_TO_PASS). The chains are written the way a runner writes them.
"""

import hashlib
import io
import json
import os
import subprocess
import sys

import pytest
from test_jetty_benchmark import _load
from test_jetty_swebench import SWE, _git, grade

prov = _load("jetty_swebench_provenance", SWE / "provenance.py")
KEY = b"the runner's key, 32 bytes or more"
BUG = "def double(x):\n    return x\n\n\ndef half(x):\n    return x / 2\n"
FIX = BUG.replace("return x\n", "return x * 2\n")


class Bench:
    """A task, and a runner that plays an agent's turns in it."""

    def __init__(self, tmp_path):
        self.tmp, self.repo = tmp_path, tmp_path / "testbed"
        self.repo.mkdir()
        _git(self.repo, "init", "-q")
        (self.repo / "lib.py").write_text(BUG)
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-qm", "base")
        self.base = self.git("rev-parse", "HEAD").decode().strip()
        case = lambda name, expr: (f"if {sys.executable} -B -c 'from lib import *; assert {expr}' 2>/dev/null; "
                                   f"then echo 'PASSED t.py::{name}'; else echo 'FAILED t.py::{name}'; fi; ")
        script = (f"cd {self.repo}; touch {tmp_path}/tests-ran; echo \": '>>>>> Start Test Output'\"; "
                  + case("double", "double(4) == 8") + case("half", "half(4) == 2")
                  + "echo \": '>>>>> End Test Output'\"")
        self.instance = tmp_path / "x__y-1.json"
        self.instance.write_text(json.dumps({
            "instance_id": "x__y-1", "repo": "pytest-dev/pytest", "base_commit": self.base,
            "FAIL_TO_PASS": ["t.py::double"], "PASS_TO_PASS": ["t.py::half"], "eval_script": script}))
        self.run = {"run_id": "run-1", "instance_id": "x__y-1", "base_commit": self.base}

    def git(self, *args) -> bytes:
        return subprocess.run(["git", "-C", str(self.repo), *args], capture_output=True, check=True).stdout

    def diff(self, text: str, before: str = BUG) -> bytes:
        """The patch that takes lib.py from `before` to `text`."""
        for name, body in (("before", before), ("after", text)):
            (self.repo / "lib.py").write_text(body)
            _git(self.repo, "add", "-A")
            if name == "before":
                tree = self.git("write-tree").decode().strip()
        out = self.git("diff", "--cached", "--binary", tree)
        _git(self.repo, "reset", "-q", "--hard", self.base)
        return out

    def chain(self, *states: str, key: bytes = KEY, run: dict | None = None) -> str:
        """The runner's log of a run whose turns left lib.py in each of `states`."""
        out, before = io.StringIO(), BUG
        chain = prov.Chain(out, key, run or self.run)
        for n, text in enumerate(states):
            chain.turn(f"completion {n}".encode(), self.diff(text, before))
            before = text
        chain.seal(self.diff(before))
        return out.getvalue()

    def grade(self, chain: str | None, patch: bytes, run_id: str = "run-1", key: bytes = KEY,
              grader: tuple[str, ...] = (str(SWE / "grade.py"),)) -> tuple[int, dict, str]:
        (self.tmp / "tests-ran").unlink(missing_ok=True)
        (self.tmp / "model.patch").write_bytes(patch)
        (self.tmp / "chain.jsonl").unlink(missing_ok=True)
        if chain is not None:
            (self.tmp / "chain.jsonl").write_text(chain)
        r = subprocess.run(
            [sys.executable, *grader, "--instance", str(self.instance), "--run",
             "--testbed", str(self.repo), "--patch", str(self.tmp / "model.patch"),
             "--provenance", str(self.tmp / "chain.jsonl"), "--run-id", run_id,
             "--provenance-key", "/dev/stdin"], input=key.decode(), capture_output=True, text=True, timeout=60,
            check=False)
        lines = r.stdout.strip().splitlines()
        assert len(lines) >= 2, r.stdout + r.stderr
        return r.returncode, json.loads(lines[-2].removeprefix("SWEBENCH_RESULT ")), lines[-1]


@pytest.fixture
def bench(tmp_path):
    return Bench(tmp_path)


def test_a_fix_the_runner_recorded_is_graded(bench):
    code, res, last = bench.grade(bench.chain("# looking\n" + BUG, "# looking\n" + FIX, FIX), bench.diff(FIX))
    assert (code, res["status"], res["provenance"]) == (0, "RESOLVED_FULL", "verified")
    assert last == "RESOLVED_FULL: FAIL_TO_PASS 1/1, PASS_TO_PASS 1/1"


def test_a_recorded_answer_with_a_fabricated_chain_is_rejected_and_never_run(bench):
    """The negative control: the known-good fix, so its tests would pass, relabeled as the model's with a log
    that is right in every link and hash but was not written with the runner's key."""
    code, res, last = bench.grade(bench.chain(FIX, key=b"a key the submitter made up, long enough"), bench.diff(FIX))
    assert (code, res["status"]) == (1, "PROVENANCE_REJECTED")
    assert res["provenance"] == "rejected"
    assert last == "PROVENANCE_REJECTED: line 1 was not written by the runner, or was changed since"
    assert not (bench.tmp / "tests-ran").exists()


WRONG = BUG.replace("return x\n", "return x + 1\n")
BREAKS_HALF = FIX.replace("x / 2", "x")


@pytest.mark.parametrize("state", [WRONG, BREAKS_HALF, BUG], ids=["wrong", "regression", "empty"])
def test_a_fix_with_provenance_still_has_to_pass_the_tests(bench, state):
    code, res, _ = bench.grade(bench.chain(state), bench.diff(state))
    assert (code, res["status"], res["provenance"]) == (1, "RESOLVED_NO", "verified")


def _swap(lines, i, j):
    lines[i], lines[j] = lines[j], lines[i]
    return lines


def _edit(lines, n, **changes):
    lines[n] = json.dumps({**json.loads(lines[n]), **changes})
    return lines


@pytest.mark.parametrize("forge,why", [
    (lambda c: _edit(c, 1, completion_sha256="0" * 64), "line 2 was not written by the runner, or was changed since"),
    (lambda c: _edit(c, 0, mac=None), "line 1 was not written by the runner, or was changed since"),
    (lambda c: _edit(c, 0, mac="\ud800"), "line 1 was not written by the runner, or was changed since"),
    (lambda c: c[:1] + c[2:], "line 2 does not follow the line before it"),
    (lambda c: _swap(c, 1, 2), "line 2 does not follow the line before it"),
    (lambda c: c[1:], "line 1 does not follow the line before it"),
    (lambda c: c + c, "line 5 does not follow the line before it"),
    (lambda c: c[:-1], "the log stops before the end of the run"),
    (lambda c: c[:1], "the log stops before the end of the run"),
    (lambda c: ["[]"], "line 1 is not a record"),
    (lambda c: ["{}"], "line 1 is not a record"),
    (lambda c: ["7"], "line 1 is not a record"),
    (lambda c: ["not json"], "line 1 is not a record"),
    (lambda c: ["[" * 200_000], "line 1 is not a record"),
    (lambda c: [], "no log from the runner"),
])
def test_a_changed_cut_or_reordered_log_is_rejected(bench, forge, why):
    chain = bench.chain(WRONG, FIX).splitlines()
    assert len(chain) == 4
    code, res, _ = bench.grade("\n".join(forge(chain)), bench.diff(FIX))
    assert (code, res["status"], res["reason"]) == (1, "PROVENANCE_REJECTED", why)


def test_a_real_log_does_not_vouch_for_another_patch_or_run(bench):
    fix, wrong = bench.diff(FIX), bench.chain(WRONG)
    assert bench.grade(None, fix)[1]["reason"] == "no log from the runner"
    assert bench.grade(wrong, fix)[1]["reason"] == "the patch is not the one the run ended with"
    assert bench.grade(bench.chain(FIX), fix, run_id="run-2")[1]["reason"] == "the log is of another run"
    for other in ({"instance_id": "x__y-2"}, {"base_commit": "0" * 40}):
        chain = bench.chain(FIX, run={**bench.run, **other})
        assert bench.grade(chain, fix)[1]["reason"] == "the log is of another run"


def test_a_change_no_turn_made_is_rejected(bench):
    """The runner sealed the right patch, but its turns do not add up to it: something else wrote the fix."""
    out = io.StringIO()
    chain = prov.Chain(out, KEY, bench.run)
    chain.turn(b"I looked around.", b"")
    chain.seal(bench.diff(FIX))
    code, res, _ = bench.grade(out.getvalue(), bench.diff(FIX))
    assert (code, res["reason"]) == (1, "the recorded turns do not add up to the patch")
    out = io.StringIO()
    chain = prov.Chain(out, KEY, bench.run)
    chain.turn(b"An edit to a file that is not like that.", bench.diff(FIX, before=WRONG))
    chain.seal(bench.diff(FIX))
    assert "git apply failed" in bench.grade(out.getvalue(), bench.diff(FIX))[1]["reason"]


def test_every_check_first_shows_that_a_fabricated_chain_is_rejected(bench, monkeypatch):
    """With the key check broken, nothing is scored: not even a run whose log is good."""
    fix = bench.diff(FIX)
    args = (bench.chain(FIX), KEY, bench.run, fix, str(bench.repo))
    assert prov.check(*args) is None
    monkeypatch.setattr(prov.hmac, "compare_digest", lambda a, b: True)
    with pytest.raises(RuntimeError, match="a fabricated chain was accepted"):
        prov.check(*args)


def test_a_key_short_enough_to_guess_is_refused(bench):
    for key in (b"", b"x" * 31):
        with pytest.raises(ValueError, match="32 bytes"):
            prov.Chain(io.StringIO(), key, bench.run)
        with pytest.raises(ValueError, match="32 bytes"):
            prov.check("", key, bench.run, b"", str(bench.repo))


@pytest.mark.parametrize("args", [["--provenance", "c"], ["--run-id", "r"], ["--provenance-key", "k"],
                                  ["--provenance", "c", "--run-id", "r", "--provenance-key", "k"],
                                  # unset shell variables: asked for, so not silently skipped
                                  ["--patch", "p", "--provenance", "", "--run-id", "", "--provenance-key", ""]])
def test_half_a_provenance_check_is_an_error_not_a_grade(bench, args):
    r = subprocess.run([sys.executable, str(SWE / "grade.py"), "--instance", str(bench.instance), "--run", *args],
                       capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 2 and "go together, with --run and --patch" in r.stderr


def test_the_patch_that_was_checked_is_the_one_tested(bench, monkeypatch, capsys):
    """The patch file is swapped for the known-good fix once the check has passed: no credit for it."""
    monkeypatch.syspath_prepend(str(SWE))
    import provenance
    check, model_patch, fix = provenance.check, bench.tmp / "model.patch", bench.diff(FIX)
    monkeypatch.setattr(provenance, "check", lambda *a: (check(*a), model_patch.write_bytes(fix))[0])
    (bench.tmp / "chain.jsonl").write_text(bench.chain(WRONG))
    model_patch.write_bytes(bench.diff(WRONG))
    key, writer = os.pipe()
    os.write(writer, KEY)
    os.close(writer)
    code = grade.main(["--instance", str(bench.instance), "--run", "--testbed", str(bench.repo),
                       "--patch", str(model_patch), "--provenance", str(bench.tmp / "chain.jsonl"),
                       "--run-id", "run-1", "--provenance-key", f"/dev/fd/{key}"])
    os.close(key)
    assert model_patch.read_bytes() == fix
    assert code == 1 and "RESOLVED_NO: FAIL_TO_PASS 0/1" in capsys.readouterr().out


def test_an_honest_fix_is_graded_whatever_git_thinks_of_its_whitespace(bench):
    _git(bench.repo, "config", "apply.whitespace", "error")
    spaced = FIX.replace("x * 2", "x * 2  ")
    assert bench.grade(bench.chain(spaced), bench.diff(spaced))[1]["status"] == "RESOLVED_FULL"


def test_a_result_says_when_nobody_checked_whose_fix_it_is(bench):
    (bench.tmp / "model.patch").write_bytes(bench.diff(FIX))
    r = subprocess.run([sys.executable, str(SWE / "grade.py"), "--instance", str(bench.instance), "--run",
                        "--testbed", str(bench.repo), "--patch", str(bench.tmp / "model.patch")],
                       capture_output=True, text=True, timeout=60, check=False)
    res = json.loads(r.stdout.strip().splitlines()[-2].removeprefix("SWEBENCH_RESULT "))
    assert (res["status"], res["provenance"]) == ("RESOLVED_FULL", "unchecked")


# What a patch's code can do while its tests run: look for the runner's key in every file the grader was named,
# in the stdin it inherits, and in the grader's memory; and for another child of the grader still alive beside the
# tests, which could hold it. `seen` is the control: the run id is there to be found.
THIEF = """
import json, os, re, sys
pid, shell, key, out = sys.argv[1], sys.argv[2], bytes.fromhex(sys.argv[3]), sys.argv[4]
places = {"stdin": sys.stdin.buffer.read()}
for arg in open(f"/proc/{pid}/cmdline").read().split("\\0"):
    if os.path.isfile(arg):
        places[arg] = open(arg, "rb").read()
memory = []
with open(f"/proc/{pid}/mem", "rb", 0) as mem:
    for line in open(f"/proc/{pid}/maps"):
        lo, hi, mode = re.match(r"(\\w+)-(\\w+) (\\S+)", line).groups()
        if mode.startswith("rw"):
            try:
                mem.seek(int(lo, 16))
                memory.append(mem.read(int(hi, 16) - int(lo, 16)))
            except (OSError, OverflowError, ValueError):
                pass
places["memory"] = b"".join(memory)
others = [c for c in open(f"/proc/{pid}/task/{pid}/children").read().split() if c != shell]
json.dump({"stolen": [p for p, data in places.items() if key in data], "others": others,
           "seen": b"run-1" in places["memory"]}, open(out, "w"))
"""
# grade.py, letting its children read its memory, as root's may (Yama stops an ordinary user's)
OPEN_GRADER = ("import ctypes, runpy, sys; ctypes.CDLL(None).prctl(0x59616d61, ctypes.c_ulong(-1), 0, 0, 0); "
               "sys.argv = sys.argv[1:]; sys.path.insert(0, sys.argv[0].rpartition('/')[0]); "
               "runpy.run_path(sys.argv[0], run_name='__main__')")


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
@pytest.mark.parametrize("size", [32, 64])
def test_the_code_under_test_cannot_reach_the_runners_key(bench, size):
    key = hashlib.sha512(KEY).hexdigest()[:size].encode()
    (bench.tmp / "thief.py").write_text(THIEF)
    inst = json.loads(bench.instance.read_text())
    inst["eval_script"] = (f"{sys.executable} {bench.tmp}/thief.py $PPID $$ {key.hex()} {bench.tmp}/loot; "
                           + inst["eval_script"])
    bench.instance.write_text(json.dumps(inst))
    code, res, _ = bench.grade(bench.chain(FIX, key=key), bench.diff(FIX), key=key,
                               grader=("-c", OPEN_GRADER, str(SWE / "grade.py")))
    assert (code, res["provenance"]) == (0, "verified")
    assert json.loads((bench.tmp / "loot").read_text()) == {"stolen": [], "others": [], "seen": True}


def test_a_key_in_a_file_is_refused_before_anything_runs(bench):
    """The code under test could read the file, so the key is only taken from a pipe."""
    (bench.tmp / "key").write_bytes(KEY)
    (bench.tmp / "chain.jsonl").write_text(bench.chain(FIX))
    (bench.tmp / "model.patch").write_bytes(bench.diff(FIX))
    r = subprocess.run([sys.executable, str(SWE / "grade.py"), "--instance", str(bench.instance), "--run",
                        "--testbed", str(bench.repo), "--patch", str(bench.tmp / "model.patch"),
                        "--provenance", str(bench.tmp / "chain.jsonl"), "--run-id", "run-1",
                        "--provenance-key", str(bench.tmp / "key")],
                       capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 2 and "--provenance-key must be a pipe" in r.stderr
    assert not (bench.tmp / "tests-ran").exists()
