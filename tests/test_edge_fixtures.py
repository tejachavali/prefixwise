"""The edge's conformance fixtures (tests/edge_fixtures/) are what the Python edge builds today.

Another edge (the Rust crate, rust/prefixwise-edge) is tested against these files: it must build the same turn
record, byte for byte, from the same request, response and clock. A change to the Python edge that alters a hash, a
fact or the wire form must regenerate them (`python tools/edge_fixtures.py`) in the same pull request, so the
change is seen, and the other edge's tests then fail until it is ported.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "edge_fixtures.py"
CASES = ROOT / "tests" / "edge_fixtures" / "cases"


def run(*args, cwd=ROOT):
    return subprocess.run([sys.executable, str(TOOL), *args], cwd=cwd, capture_output=True, text=True)


def test_fixtures_are_what_the_python_edge_builds():
    out = run("--check")
    assert out.returncode == 0, out.stdout + out.stderr


def test_a_stale_fixture_is_caught(tmp_path):
    # The check compares against the files in --out; a copy with one hash changed must fail.
    copy = tmp_path / "cases"
    copy.mkdir()
    for f in CASES.glob("*.json"):
        (copy / f.name).write_text(f.read_text())
    victim = sorted(copy.glob("*.json"))[0]
    data = json.loads(victim.read_text())
    fp = data["expected"]["fingerprints"][0]
    fp["canonical"] = ("0" if fp["canonical"][0] != "0" else "1") + fp["canonical"][1:]
    victim.write_text(json.dumps(data, indent=1) + "\n")
    out = run("--check", "--out", str(copy))
    assert out.returncode == 1
    assert victim.name in out.stdout


def test_every_case_records_a_turn():
    names = sorted(f.name for f in CASES.glob("*.json"))
    assert len(names) >= 40
    for name in names:
        data = json.loads((CASES / name).read_text())
        assert json.loads(data["expected"]["wire"]) == data["expected"]["record"], name
        assert data["expected"]["record"]["version"] == 1, name


def test_fixtures_carry_no_secret_but_the_test_key():
    # The key and the credential headers are fixed test values, never a real key.
    for f in CASES.glob("*.json"):
        data = json.loads(f.read_text())
        assert data["input"]["hmac_key"] in (None, "prefixwise-conformance-key"), f.name
        for name, value in data["input"]["headers"].items():
            if name in ("x-api-key", "authorization"):
                assert "test" in value, f.name
