"""Synthetic nvidia-smi captures; no GPU or NVIDIA tools required."""

import json
import os

import pytest

from prefixwise import accelerator as gpu
from prefixwise.trace_file import TraceFileError

HEADER = "timestamp, index, utilization.gpu [%], memory.used [MiB], memory.total [MiB]"
ROW = "2026/04/01 12:00:00.001, 9715, 99 %, 400 MiB, 800 MiB"


def capture(tmp_path, *rows):
    path = tmp_path / "private-name.csv"
    path.write_text("\r\n".join((HEADER, *rows)), encoding="utf-8-sig")
    return gpu.summarize(path)


def test_device_local_samples_and_gaps(tmp_path):
    result = capture(tmp_path, ROW, ROW,
                     "2026/04/01 12:00:00.501, 9514, 0 %, 0 MiB, 40 MiB",
                     "2026/04/01 12:00:04.000, 9715, 100 %, 800 MiB, 800 MiB",
                     "2026/04/01 11:59:59.999, 9715, 1 %, 20 MiB, 800 MiB")
    assert result["status"] == "observed"
    assert (result["rows"], result["duplicate_rows"], result["invalid_rows"]) == (5, 1, 0)
    a, b = result["devices"]
    assert a == {
        "samples": 3, "start_offset_ms": 0, "span_ms": 4001, "max_gap_ms": 3999,
        "utilization_pct": {"samples": 3, "median": 99, "peak": 100, "at_100": 1},
        "memory_used_mib": {"samples": 3, "median": 400, "peak": 800}, "memory_total_mib": 800,
        "paired_samples": 3, "min_headroom_mib": 0, "at_capacity": 1,
    }
    assert (b["start_offset_ms"], b["span_ms"], b["max_gap_ms"]) == (502, 0, None)
    assert b["min_headroom_mib"] == 40 and b["at_capacity"] == 0
    assert b["utilization_pct"]["peak"] == 0
    text = "\n".join(gpu.render(result, True))
    assert "1/3 at 100%" in text and "minimum headroom 0 MiB" in text and "gap 3999 ms" in text
    assert "not attributed" in text
    for private in ("private-name", "9715", "9514", "2026/"):
        assert private not in text + json.dumps(result)


def test_partial_coverage_never_imputes_capacity(tmp_path):
    result = capture(tmp_path, ROW, "2026/04/01 12:00:01.000, 9715, [N/A], 799 MiB, N/A",
                     "2026/04/01 12:00:02.000, 9715, 2 %, [Not Supported], 800 MiB")
    assert result["status"] == "partial"
    device, = result["devices"]
    assert device["utilization_pct"] == {"samples": 2, "median": 50.5, "peak": 99, "at_100": 0}
    assert device["memory_used_mib"] == {"samples": 2, "median": 599.5, "peak": 799}
    assert device["min_headroom_mib"] == 400 and device["paired_samples"] == 1
    assert "0/1 pair." in "\n".join(gpu.render(result, False))


def test_unknown_not_zero(tmp_path):
    assert capture(tmp_path)["status"] == "unavailable"
    result = capture(tmp_path, "2026/04/01 12:00:01.500, 0, N/A, N/A, N/A")
    assert result["status"] == "unavailable"
    device, = result["devices"]
    assert device["utilization_pct"]["at_100"] is None
    assert device["memory_used_mib"]["median"] is None
    assert device["at_capacity"] is device["min_headroom_mib"] is None
    assert "0%" not in "\n".join(gpu.render(result, False))


@pytest.mark.parametrize("bad", [
    ROW.replace(".001", ".002").replace("400 MiB, 800 MiB", "801 MiB, N/A"),
    ROW.replace("99 %", "100 %"),  # same timestamp with a conflicting value
    ROW.replace(".001", ".002").replace("800 MiB", "900 MiB"),  # capacity changed
    ROW.replace("99 %", "101 %"), ROW.replace("99 %", "99"), ROW.replace("99 %", "NaN %"),
    ROW.replace("800 MiB", "0 MiB"), ROW.replace("400 MiB", "801 MiB"), ROW.replace("400 MiB", "-1 MiB"),
    ROW.replace("MiB", "MB"), ROW.replace("9715", "1" * 5000), ROW.replace("9715", "private-label"),
    ROW.replace("04/01", "02/30"), ROW.replace(".001", ""), ROW + ", extra", HEADER, "private-label",
])
def test_invalid_row_withholds_entire_capture(tmp_path, bad):
    result = capture(tmp_path, ROW, ROW.replace("9715", "0"), bad)
    assert result == {"status": "ambiguous", "rows": 3, "invalid_rows": 1, "duplicate_rows": 0, "devices": []}
    text = "\n".join(gpu.render(result, True))
    assert "withheld" in text and "private-label" not in text and "99%" not in text


@pytest.mark.parametrize("content", [b"", b"private-header", b"\xff", HEADER.replace("MiB", "GB").encode()])
def test_errors_do_not_include_file_or_contents(tmp_path, content):
    path = tmp_path / "private-file"
    path.write_bytes(content)
    with pytest.raises(TraceFileError) as exc:
        gpu.summarize(path)
    assert "private" not in str(exc.value)


def test_regular_file_only(tmp_path):
    file = tmp_path / "capture"
    file.write_text(HEADER)
    link = tmp_path / "link"
    link.symlink_to(file)
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    for path in (tmp_path, link, pipe, tmp_path / "missing"):
        with pytest.raises(TraceFileError):
            gpu.summarize(path)


def test_limits_apply_before_deduplication(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "MAX_RECORDS", 1)
    with pytest.raises(TraceFileError, match="samples"):
        capture(tmp_path, ROW, ROW)
    monkeypatch.setattr(gpu, "MAX_BYTES", len(HEADER))
    with pytest.raises(TraceFileError, match="bytes"):
        capture(tmp_path, ROW)
