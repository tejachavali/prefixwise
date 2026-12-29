"""The evidence in a named export and a separate device snapshot stays separate."""

import json

import pytest

from prefixwise import registry, trace_file
from prefixwise.cli import main
from test_accelerator import HEADER
from test_inspect import MARK, chat, otlp, row, waste
from test_registry import register


def gpu_capture(tmp_path):
    path = tmp_path / f"{MARK}.csv"
    path.write_text(HEADER + "\n2026/01/01 12:00:00.000, 8745, 100 %, 800 MiB, 800 MiB\n")
    return path


def marked(n):
    return dict(chat(n, trace=n, tenant__id=MARK, prefixwise__request_id=f"{MARK}-{n}",
                     prefixwise__exact_input="a" * 64, prefixwise__exact_scope="b" * 64,
                     prefixwise__first_token_ns=1_000_000, prefixwise__decode_ns=4_000_000,
                     gen_ai__usage__output_tokens=3), status={"code": 1})


def test_optional_evidence_does_not_require_a_cache_verdict(tmp_path, capsys):
    path = register(tmp_path, otlp(marked(1), marked(2)))
    gpu = gpu_capture(tmp_path)
    before = path.read_bytes(), gpu.read_bytes()
    for view in ("observe", "diagnose"):
        args = [view, "--registry", str(tmp_path), "--app", "sample", "--gpu-csv", str(gpu)]
        assert main([*args, "--json"]) == 0
        raw = capsys.readouterr().out
        report = json.loads(raw)
        assert report == registry.app_report(tmp_path, "sample", view, gpu_csv=gpu)
        assert report.pop("accelerator")["devices"][0]["min_headroom_mib"] == 0
        assert report == registry.app_report(tmp_path, "sample", view)
        assert report["observations"]["generation"]["paired"]["decode_longer"] == 2
        assert report["observations"]["repeated"]["additional_calls"] == 1
        if view == "diagnose":
            assert report["review"]["status"] == "abstain"
            assert len(report["findings"]) == 2
        else:
            assert "findings" not in report
        for option in ([], ["--verbose"]):
            assert main(args + option) == 0
            text = capsys.readouterr().out
            assert "Decode per token after the first: p50 2 ms" in text
            assert "Exact inputs:" in text and "not attributed" in text
            for phrase in ("shorter output budget", "before considering reuse"):
                assert (phrase in text) == (view == "diagnose")
            assert all(s not in text + raw for s in (MARK, "a" * 64, "b" * 64, "8745", "2026/"))
    assert (path.read_bytes(), gpu.read_bytes()) == before


@pytest.mark.parametrize("evidence", ["inferred: ", "confirmed: ", ""])
def test_device_samples_never_confirm_a_placement_verdict(tmp_path, evidence):
    path = register(tmp_path, *(waste(i, cause, 50, evidence=evidence + MARK)
                               for i, cause in enumerate(("evicted", "routing_miss"))))
    review = trace_file.inspect_file(str(path))["review"]
    assert {f["what"] for f in review["findings"]} == {"the verdict reports an eviction",
                                                      "the verdict reports a routing miss"}
    for gpu in (None, gpu_capture(tmp_path)):
        report = registry.app_report(tmp_path, "sample", "diagnose", gpu_csv=gpu)
        assert report["review"] == review and not report["findings"]
        text = registry.render("diagnose", report, True)
        assert "may be inferred" in text and "ledger report" in text
        assert "memory full" not in text and MARK not in text


def test_gpu_input_is_explicit_and_bad_header_never_prints_partial_json(tmp_path, capsys):
    register(tmp_path, row())
    bad = tmp_path / "gpu.csv"
    bad.write_text(MARK)
    assert "accelerator" not in registry.app_report(tmp_path, "sample")
    with pytest.raises(trace_file.TraceFileError):
        registry.app_report(tmp_path, "sample", "doctor", gpu_csv=bad)
    assert main(["observe", "--registry", str(tmp_path), "--app", "sample", "--gpu-csv", str(bad), "--json"]) == 2
    out = capsys.readouterr()
    assert not out.out and "header" in out.err and MARK not in out.err
