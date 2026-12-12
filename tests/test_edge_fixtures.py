"""The edge's conformance fixtures (tests/edge_fixtures/) are what the Python edge builds today.

Another edge (a Rust crate, planned under rust/prefixwise-edge) is to be tested against these files: it must build
the same turn record, byte for byte, from the same request, response and clock. A change to the Python edge that
alters a hash, a fact or the wire form must regenerate them (`python tools/edge_fixtures.py`) in the same pull
request, so the change is seen, and the other edge's tests then fail until it is ported.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "edge_fixtures.py"
CASES = ROOT / "tests" / "edge_fixtures" / "cases"


def run(*args):
    return subprocess.run([sys.executable, str(TOOL), *args], cwd=ROOT, capture_output=True, text=True)


def test_fixtures_are_what_the_python_edge_builds():
    out = run("--check")
    assert out.returncode == 0, out.stdout + out.stderr


def test_a_stale_fixture_is_caught(tmp_path):
    # The check compares against the files in --out; a copy with one hash changed must fail.
    copy = tmp_path / "cases"
    copy.mkdir()
    for f in CASES.glob("*.json"):
        (copy / f.name).write_text(f.read_text())
    victim = copy / "anthropic_string_message.json"  # (a turn with blocks)
    data = json.loads(victim.read_text())
    fp = data["expected"]["fingerprints"][0]
    fp["canonical"] = ("0" if fp["canonical"][0] != "0" else "1") + fp["canonical"][1:]
    victim.write_text(json.dumps(data, indent=1) + "\n")
    out = run("--check", "--out", str(copy))
    assert out.returncode == 1
    assert victim.name in out.stdout


def test_every_case_records_a_turn():
    names = sorted(f.name for f in CASES.glob("*.json"))
    assert len(names) >= 50  # (the corpus; --check compares the exact set)
    for name in names:
        data = json.loads((CASES / name).read_text())
        assert json.loads(data["expected"]["wire"]) == data["expected"]["record"], name
        assert data["expected"]["record"]["version"] == 1, name


def test_fixtures_carry_no_secret_but_the_test_key():
    # The key and the credential headers are fixed test values, never a real key: each names itself a test.
    for f in CASES.glob("*.json"):
        data = json.loads(f.read_text())
        assert data["input"]["hmac_key"] in (None, "prefixwise-conformance-key"), f.name
        for name, value in data["input"]["headers"].items():
            if name in ("x-api-key", "authorization") and value:  # (an empty one is a case of its own)
                assert value.removeprefix("Bearer ").startswith(("sk-ant-test-", "sk-test-")), f.name


def test_the_same_text_in_nfc_and_nfd_is_one_canonical_block():
    # The fixtures pin this down for every edge: canonical hashes are of NFC text, raw hashes of the bytes sent.
    nfc, nfd = (json.loads((CASES / f"anthropic_{form}.json").read_text())["expected"]["fingerprints"]
                for form in ("nfc", "nfd"))
    assert [b["canonical"] for b in nfc] == [b["canonical"] for b in nfd]
    assert all(a["raw"] != b["raw"] for a, b in zip(nfc, nfd))
