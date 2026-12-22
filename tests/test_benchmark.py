"""Keep the quick edge profile within its measured work per request."""

import json
import subprocess
import sys
from pathlib import Path


def test_quick_profile_budget(tmp_path):
    bench = Path(__file__).resolve().parents[1] / "benchmarks" / "bench.py"
    subprocess.run([sys.executable, str(bench), "--quick", "--only", "profile", "--out", str(tmp_path)],
                   check=True)
    report, = tmp_path.glob("*.json")
    result = json.loads(report.read_text())["profile"]
    assert result["requests"] == 64
    # Zero means cProfile stopped seeing the function, so the gate would be blind.
    assert 0 < result["json_encodes_per_request"] <= 55
    assert 0 < result["fingerprint_passes_per_request"] <= 2
