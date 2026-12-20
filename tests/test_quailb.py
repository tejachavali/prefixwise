"""Stage-1 BIO-4 reproduction helpers (experiments/quailb): counting, packing, GPU summary."""

import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "quailb"))

from build_requests import join_plan, prefix_reuse  # noqa: E402
from gpu_summary import busy_seconds, parse_smi, verdict  # noqa: E402
from pack_replay import chunks_by_anchor, packed_prompt, split_suffixes  # noqa: E402


def test_join_plan_follows_stock_vllm_order():
    # 3 reports, 2 serious; terms: t0 neuro, t1 neuro+cardio, t2 cardio
    serious = {"r0": True, "r1": False, "r2": True}
    neuro = {"t0": True, "t1": True, "t2": False}
    cardio = {"t0": False, "t1": True, "t2": True}
    # r2 experienced no neurological reaction, so join 1 drops it
    experienced = {("r0", "t0"): True}
    plan = join_plan(serious, neuro, cardio, experienced)
    assert plan["join1"] == [("r0", "t0"), ("r0", "t1"), ("r2", "t0"), ("r2", "t1")]
    assert plan["join2"] == [("r0", "t1"), ("r0", "t2")]


def test_prefix_reuse_counts_each_prefix_once_per_join():
    prefix = {"r0": 100, "r2": 50}
    suffix = {"t0": 5, "t1": 7, "t2": 6}
    pairs = [("r0", "t0"), ("r0", "t1"), ("r2", "t0")]
    reuse = prefix_reuse(pairs, prefix, suffix)
    assert reuse["prompt_tokens"] == 105 + 107 + 55
    assert reuse["must_compute"] == 100 + 50 + 5 + 7 + 5
    assert reuse["cacheable"] == 100


FRAME = ("\n\n(The document above is DOCUMENT 0.)\n\nEvaluate TRUE or FALSE "
         "for the following question: Does ... DOCUMENT 1 ...?")
TAIL = "\nANSWER:<|im_end|>\n<|im_start|>assistant\n"


def test_split_suffixes_finds_label_terms_and_tail():
    suffixes = [f"\n\nDOCUMENT 1:\n{t}{TAIL}" for t in ("Headache", "Hypotension", "Hair loss")]
    label, terms, tail = split_suffixes(suffixes)
    assert label == "\n\nDOCUMENT 1:\n"
    assert terms == ["Headache", "Hypotension", "Hair loss"]
    assert tail == TAIL


def test_chunks_keep_one_anchor_per_prompt_and_order():
    pairs = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2)]
    assert chunks_by_anchor(pairs, 2) == [[0, 1], [2], [3, 4]]


def test_packed_prompt_keeps_report_prefix_and_numbers_terms():
    prefix = "<turn>REPORT TEXT" + FRAME
    p = packed_prompt(prefix, ["Headache", "Rash"], TAIL)
    assert p.startswith("<turn>REPORT TEXT\n\n(The document above is DOCUMENT 0.)")
    assert "DOCUMENT 1:\nHeadache" in p and "DOCUMENT 2:\nRash" in p
    assert "DOCUMENTS 1 to 2" in p and p.endswith(TAIL)


def test_packed_prompt_accepts_literal_marker_and_rejects_unknown_layout():
    p = packed_prompt("R\n\n(The document above is DOCUMENT {0}.)\n\nQ", ["A"], TAIL)
    assert p.startswith("R\n\n(The document above is DOCUMENT 0.)")
    with pytest.raises(ValueError):
        packed_prompt("no note here", ["A"], TAIL)


HEADER = "timestamp, utilization.gpu [%], power.draw [W], memory.used [MiB]\n"


def _row(t, util):
    stamp = datetime.fromtimestamp(t).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]
    return f"{stamp}, {util} %, 300.00 W, 70000 MiB\n"


def test_busy_seconds_integrates_utilization_inside_the_window():
    t = 1_800_000_000.0
    csv = HEADER + "".join(_row(t + i, u) for i, u in enumerate([100, 50, 0, 100, 100]))
    samples = parse_smi(csv)
    assert samples[0]["util"] == 100 and samples[0]["power_w"] == 300.0
    # window [t+1, t+4): periods ending at t+2 (0%), t+3 (100%), t+4 (100%)
    assert busy_seconds(samples, t + 1, t + 4) == 2.0


def test_verdict_checks_runtime_and_utilization_tolerance():
    exp = {"runtime_s": 100.0, "util": 0.36}
    assert verdict({"runtime_s": 110.0, "util": 0.40}, exp)["pass"]
    assert not verdict({"runtime_s": 120.0, "util": 0.40}, exp)["pass"]
    assert not verdict({"runtime_s": 100.0, "util": 0.60}, exp)["pass"]
