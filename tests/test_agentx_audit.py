"""Synthetic protocol tests for the offline AgentX audit."""
import importlib.util
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "agentx_audit" / "audit.py"
spec = importlib.util.spec_from_file_location("agentx_audit", SCRIPT)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)

START = 1_704_067_200_000_000_000  # 2024-01-01 UTC
PRIVATE = "private-marker-78"
TT, E2E = a.LAT
GPU = """timestamp, index, power.draw [W]
2024/01/01 00:00:00.000, 0, 100 W
2024/01/01 00:00:01.000, 0, 200 W
2024/01/01 00:00:02.000, 0, 300 W
"""
TABLE = """Metric,unit,avg,p50,p95,p99,count
Time to First Token (TTFT),ms,20,20,29,29.8,2
Request Latency (ms),,400,400,400,400,2
Request Count,requests,2,,,,
Error Request Count,requests,0,,,,
"""


def payload(n=2):
    return {"input_config": {"header": PRIVATE}, "metadata": {"submission_valid": True},
            "request_count": {"unit": "requests", "avg": n},
            "error_request_count": {"unit": "requests", "avg": 0},
            TT: {"unit": "us", "avg": 20000, "count": n, "p50": 20000,
                 "p95": 29000, "p99": 29800},
            E2E: {"unit": "s", "count": n, "avg": .4, "p50": .4, "p95": .4, "p99": .4}}


def point(id_, first=10, phase="profiling", err=None, cancel=False):
    return {"metadata": {"benchmark_phase": phase, "x_request_id": id_,
                         "request_start_ns": START+500_000_000,
                         "request_end_ns": START+1_500_000_000, "was_cancelled": cancel},
            "metrics": {TT: {"value": first, "unit": "ms"},
                        E2E: {"value": 400, "unit": "ms"}}, "error": err}


def line(id_, cause="none", status=200):
    return {"status": status, "request_id": id_, "cause": cause,
            "prompt_tokens": 100, "cached_tokens": 10 if cause == "evicted" else 90}


def jl(*rows):
    return "\n".join(json.dumps(r) for r in rows)


class AuditTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.ledger = self.root / "requests.jsonl"
        self.mapping = self.root / "pairs.csv"
        self.ledger.write_text(jl(line("b"), line("a", "evicted")))
        self.gpu = self.root / "gpu.csv"
        self.gpu.write_text(GPU)
        self.files = {a.JSON: json.dumps(payload()), a.ROWS: jl(point("a"), point("b", 30))}

    def collect(self, **kw):
        return a.collect(self.files, set(), **kw)

    def cli(self, *argv, expected=0):
        p = subprocess.run([sys.executable, "-B", str(SCRIPT), *map(str, argv)],
                           text=True, capture_output=True)
        self.assertEqual(p.returncode, expected, p.stdout + p.stderr)
        self.assertNotIn(PRIVATE, p.stdout+p.stderr)
        return json.loads(p.stdout)

    def test_mapped_join_preserves_warmup_and_extra_ledger_rows(self):
        self.files[a.ROWS] += "\n" + jl(point("w", 999, "warmup"))
        self.ledger.write_text(jl(line("2"), line("1", "evicted"), line("3"), line("4")))
        self.mapping.write_text("x_request_id,request_id\nw,3\nb,2\na,1\n")
        for name, blob in self.files.items():
            (self.root / name).write_text(blob)
        result = self.cli(self.root, "--ledger", self.ledger, "--id-map", self.mapping,
                          expected=1)["runs"]["run_001"]
        self.assertEqual(result["flags"], ["ledger_success_outside_known_phases"])
        ledger = result["prefixwise"]
        self.assertEqual(ledger["ledger_success"], 4)
        self.assertEqual(ledger["matched_explicit_warmup"], 1)
        self.assertEqual(ledger["ledger_success_unexplained"], 1)
        self.assertEqual(ledger["profiling_cached_pct"], 50)
        self.assertEqual(ledger["observed_latency_ms_by_cause"]["evicted"][TT]["avg"], 10)

    def test_partial_map_never_joins_by_coincidence(self):
        self.mapping.write_text("x_request_id,request_id\na,a\n")
        x = self.collect(ledger=self.ledger, id_map=self.mapping)
        self.assertIn("no_complete_profile_id_join", x["flags"])
        self.assertEqual(x["prefixwise"]["matched_profile_success"], 1)
        self.assertNotIn("observed_latency_ms_by_cause", x["prefixwise"])
        self.assertNotIn("profiling_cached_pct", x["prefixwise"])

    def test_invalid_map_disables_ledger(self):
        for data in ("", "a,b\na,a", "a,b\nb,b", "a,", "a,b,c", "a,\"b"):
            with self.subTest(data=data):
                self.mapping.write_text("x_request_id,request_id\n" + data)
                x = self.collect(ledger=self.ledger, id_map=self.mapping)
                self.assertIn("invalid_id_map", x["flags"])
                self.assertNotIn("prefixwise", x)

    def test_id_map_requires_ledger(self):
        result = self.cli(self.root, "--id-map", self.mapping, expected=2)
        self.assertEqual(result["error"], "id_map_requires_ledger")

    def test_json_and_csv_match(self):
        self.files[a.CSV] = TABLE
        x = self.collect()
        self.assertEqual(x["flags"], [])
        self.assertTrue(x["submission_valid"])
        self.assertEqual(x["metrics_ms"][TT]["p95"], 29)
        self.assertEqual(x["metrics_ms"][E2E]["p50"], 400)

    def test_csv_only(self):
        x = a.collect({a.CSV: TABLE}, set())
        self.assertEqual(x["metrics_ms"][TT]["p50"], 20)
        self.assertEqual(x["summary_source"], "csv")

    def test_no_guess_from_log_tail_or_missing_units(self):
        for body in ("TTFT,2,7,20,32", "Metric,Avg,P95\nTTFT,15,19"):
            self.assertIn("unreadable_csv", a.collect({a.CSV: body}, set())["flags"])

    def test_cancelled_and_failed_not_in_percentiles(self):
        self.files = {a.ROWS: jl(point("1"), point("2", 30),
                                 point("w", 999, "warmup"), point("3", 999, cancel=True),
                                 point("4", 999, err={"message": PRIVATE}))}
        x = self.collect()
        self.assertEqual(x["profile_error_count"], 2)
        self.assertEqual(x["record_counts"]["warmup"], 1)
        self.assertEqual(x["metrics_ms"][TT]["p50"], 20)
        self.assertAlmostEqual(x["metrics_ms"][TT]["p95"], 29)
        self.assertNotIn(PRIVATE, str(x))

    def test_json_csv_disagree(self):
        self.files[a.CSV] = TABLE.replace("20,20,29", "20,20,28")
        self.assertIn("json_csv_disagree", self.collect()["flags"])

    def test_summary_record_conflict_blocks_attribution(self):
        for p in (payload(1), payload()):
            p[TT]["avg"] = 60000
            self.files[a.JSON] = json.dumps(p)
            x = self.collect(ledger=self.ledger)
            self.assertIn("summary_record_mean_disagrees", x["flags"])
            self.assertNotIn("observed_latency_ms_by_cause", x["prefixwise"])

    def test_missing_metric_is_never_zero(self):
        r = point("a")
        del r["metrics"][TT]
        x = a.collect({a.ROWS:jl(r)}, set())
        self.assertEqual(x["metrics_ms"][TT], {"count":0})
        self.assertIn(TT+"_coverage", x["flags"])

    def test_unknown_phase_excluded(self):
        self.files[a.ROWS] += "\n" + jl(point("q", 999, phase=None))
        x = self.collect(ledger=self.ledger)
        self.assertIn("unknown_phase", x["flags"])
        self.assertNotIn("observed_latency_ms_by_cause", x["prefixwise"])

    def test_nan_negative_bool_and_bad_units(self):
        for key, v in (("avg", -1), ("avg", float("nan")), ("count", True),
                       ("unit", "jiffies"), ("p99", 2)):
            p = payload()
            p[TT][key] = v
            with self.assertRaises(ValueError):
                a.summary(p)

    def test_error_only_metric_absent(self):
        p = payload()
        del p["error_request_count"]
        x = a.collect({a.JSON:json.dumps(p)}, set())
        self.assertIsNone(x["profile_error_count"])

    def test_invalid_submission(self):
        p = payload()
        p["metadata"]["submission_valid"] = False
        self.files[a.JSON] = json.dumps(p)
        self.assertIn("invalid_submission", self.collect()["flags"])

    def test_strict_join_with_extra_rows(self):
        self.ledger.write_text(jl(line("b"), line("a","evicted"), line("c",status=499),
                                  line("d"), line("e")))
        self.files[a.ROWS] += "\n"+jl(point("d", phase="warmup"))
        p = self.collect(ledger=self.ledger)["prefixwise"]
        self.assertEqual(p["ledger_success_minus_profile_success"], 2)
        self.assertEqual(p["matched_explicit_warmup"], 1)
        self.assertEqual(p["ledger_success_unexplained"], 1)
        self.assertEqual(p["ledger_failed"], 1)
        self.assertEqual(p["profiling_cached_pct"], 50)
        self.assertEqual(p["observed_latency_ms_by_cause"]["evicted"][TT]["avg"], 10)

    def test_never_match_by_position(self):
        self.ledger.write_text(jl(line("b"),line("c")))
        p = self.collect(ledger=self.ledger)
        self.assertIn("no_complete_profile_id_join", p["flags"])
        self.assertNotIn("observed_latency_ms_by_cause", p["prefixwise"])

    def test_only_explicit_warmup_matches_explain_excess(self):
        self.files = {a.ROWS: jl(*(point(str(i)) for i in range(6)))}
        self.ledger.write_text(jl(*(line(str(i)) for i in range(10))))
        p = self.collect(ledger=self.ledger)["prefixwise"]
        self.assertEqual(p["ledger_success_minus_profile_success"], 4)
        self.assertEqual(p["ledger_success_unexplained"], 4)
        self.files[a.ROWS] += "\n" + jl(*(point(str(i), phase="warmup") for i in range(6,10)))
        p = self.collect(ledger=self.ledger)["prefixwise"]
        self.assertEqual(p["matched_explicit_warmup"], 4)
        self.assertEqual(p["ledger_success_unexplained"], 0)

    def test_partial_coverage_blocks_cause_table(self):
        r = point("a")
        del r["metrics"][TT]
        self.files = {a.ROWS: jl(r, point("b"))}
        p = self.collect(ledger=self.ledger)
        self.assertNotIn("observed_latency_ms_by_cause", p["prefixwise"])

    def test_cancelled_run_has_no_board_estimate(self):
        p = payload()
        p["was_cancelled"] = True
        self.files[a.JSON] = json.dumps(p)
        self.assertIsNone(self.collect(gpu=self.gpu, utc=True)["energy"])

    def test_duplicate_profile_id(self):
        self.files[a.ROWS] = jl(point("a"),point("a"))
        self.assertIn("unreadable_or_duplicate_records", self.collect()["flags"])

    def test_duplicate_ledger_id(self):
        self.ledger.write_text(jl(line("a"),line("b"),line("b")))
        self.assertIn("invalid_ledger", self.collect(ledger=self.ledger)["flags"])

    def test_clipped_board_energy(self):
        x = self.collect(gpu=self.gpu, utc=True)["energy"]
        self.assertEqual(x["seconds"], 1)
        self.assertAlmostEqual(x["board_Wh"], 200/3600)

    def test_reject_naive_timezone(self):
        self.assertIsNone(self.collect(gpu=self.gpu)["energy"])

    def test_power_missing_endpoint_gap_or_mixed_device(self):
        for csv in (GPU.rsplit("\n",2)[0], GPU.replace("02.000", "05.000"),
                    GPU.replace(", 0, 200 W", ", 1, 200 W"), GPU.replace("02.000","00.000")):
            self.gpu.write_text(csv)
            self.assertIsNone(self.collect(gpu=self.gpu, utc=True)["energy"])

    def test_tar_nested_dirs_no_raw_data_or_paths(self):
        f = self.root / (PRIVATE+".tar.gz")
        with tarfile.open(f, "w:gz") as tar:
            for name, content in [(PRIVATE+"/"+a.JSON, self.files[a.JSON]),
                                  ("another/"+a.CSV, TABLE), ("inputs.json", PRIVATE)]:
                raw = content.encode()
                info = tarfile.TarInfo(name)
                info.size = len(raw)
                tar.addfile(info, io.BytesIO(raw))
        x = self.cli(f)
        self.assertEqual(len(x["runs"]), 2)
        self.assertFalse((self.root / "inputs.json").exists())
        self.assertIn("error", self.cli(f,"--ledger",self.ledger,expected=2))

    def test_zip_and_directory_single_count(self):
        with zipfile.ZipFile(self.root/"one.zip", "w") as f:
            f.writestr("renamed/"+a.JSON, self.files[a.JSON])
        (self.root/a.CSV).write_text(TABLE)
        x = self.cli(self.root, self.root/a.CSV)
        self.assertEqual(len(x["runs"]),2)

    def test_unsafe_zip_path(self):
        with zipfile.ZipFile(self.root/"bad.zip", "w") as f:
            f.writestr("../"+a.JSON, self.files[a.JSON])
        self.assertEqual(self.cli(self.root,expected=2)["unreadable_inputs"],1)

    def test_corrupt_private_json(self):
        (self.root/a.JSON).write_text('{'+PRIVATE)
        self.assertIn("unreadable_json",self.cli(self.root,expected=2)["runs"]["run_001"]["flags"])

    def test_no_ttft_or_latency(self):
        (self.root/a.ROWS).write_text(jl(point("x",cancel=True)))
        self.assertEqual(self.cli(self.root,expected=2)["runs"]["run_001"]["profile_success_count"],0)

    def test_malformed_archive_recovered_with_valid_neighbor(self):
        (self.root/"malformed.tgz").write_bytes(b"not an archive")
        (self.root/a.CSV).write_text(TABLE)
        self.assertEqual(self.cli(self.root,expected=1)["unreadable_inputs"],1)


if __name__ == "__main__":
    unittest.main()
