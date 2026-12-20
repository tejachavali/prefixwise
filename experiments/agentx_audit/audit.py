"""Read AgentX exports in place. Only counts, times and fixed labels go to stdout."""
import argparse
import csv
import datetime as dt
import io
import json
import math
import re
import sys
import tarfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

JSON = "profile_export_aiperf.json"
CSV = "profile_export_aiperf.csv"
ROWS = "profile_export.jsonl"
LIMIT = {JSON: 8 << 20, CSV: 8 << 20, ROWS: 96 << 20}
LAT = ("time_to_first_token", "request_latency")
COUNTS = ("request_count", "error_request_count")
PCTS = ("p50", "p95", "p99")
SCALE = {"ms": 1, "millisecond": 1, "milliseconds": 1, "s": 1000,
         "sec": 1000, "seconds": 1000, "us": .001, "μs": .001, "ns": .000001}
ARCHIVES = (".tar.gz", ".tar", ".tgz", ".tar.xz", ".tar.bz2", ".zip")


def check(condition):
    if not condition:
        raise ValueError("invalid input")


def number(x, *, integer=False):
    check(isinstance(x, (float, int, str)) and not isinstance(x, bool))
    f = float(x)
    check(math.isfinite(f) and f >= 0)
    if integer:
        check(f.is_integer() and f < 2**53)
        return int(f)
    return f


def ms(x, unit):
    check(isinstance(unit, str))
    scale = SCALE.get(unit.strip().casefold())
    check(scale is not None)
    return number(number(x) * scale)


def unique_fields(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs))
    return obj


def parse(line):
    obj = json.loads(line, object_pairs_hook=unique_fields)
    check(isinstance(obj, dict))
    return obj


def norm(s):
    return re.sub("[^a-z0-9]", "", s.lower())


def csv_metrics(blob):
    """Read only labelled statistics. A truncated console table is not evidence."""
    names = {norm(k): k for k in (*LAT, *COUNTS)}
    names.update(ttft=LAT[0], timetofirsttokenttft=LAT[0], e2elatency=LAT[1],
                 requestlatencye2e=LAT[1], endtoendrequestlatency=LAT[1],
                 requestlatencye2el=LAT[1])
    fields = {"average": "avg", "mean": "avg", "median": "p50", "unit": "unit",
              "units": "unit", "value": "avg", "count": "count", "avg": "avg"}
    for stat in PCTS:
        for alias in (stat, stat[1:], stat[1:] + "thpercentile", "percentile" + stat[1:]):
            fields[alias] = stat
    header, metrics = [], {}
    for row in csv.reader(io.StringIO(blob)):
        if not row:
            continue
        titles = [norm(s) for s in row]
        labels = {"metric", "metricname", "name"}
        if labels.intersection(titles) and any(t in fields for t in titles):
            header = ["name" if t in labels else fields.get(t) for t in titles]
            check(header.count("name") == 1)
            continue
        if not header:
            continue
        cells = {}
        for key, cell in zip(header, row):
            if key and cell.strip().lower() not in ("", "-", "n/a", "na", "null", "none"):
                check(key not in cells)
                cells[key] = cell.strip()
        name = cells.pop("name", "")
        u = re.search(r"[\[(]([a-zA-Zµμ]+)[\])]\s*$", name)
        if u and u[1].casefold() in {*SCALE, "requests", "count"}:
            name = name[:u.start()]
            if "unit" in cells:
                check(cells["unit"].casefold() == u[1].casefold())
            cells["unit"] = u[1]
        k = names.get(norm(name))
        if k:
            check(k not in metrics)
            metrics[k] = cells
    check(metrics)
    return metrics


def summary(doc):
    out = {}
    for k in (*LAT, *COUNTS):
        if k not in doc:
            continue
        row = doc[k]
        check(isinstance(row, dict))
        if k in COUNTS:
            out[k] = number(row["avg"], integer=True)
            continue
        stats = {s: ms(row[s], row["unit"]) for s in ("avg", *PCTS) if s in row}
        check(stats)
        values = [stats[s] for s in PCTS if s in stats]
        check(values == sorted(values))
        if "count" in row:
            stats["count"] = number(row["count"], integer=True)
        out[k] = stats
    check(out)
    for key in ("submission_valid", "was_cancelled"):
        seen = []
        for d in (doc, doc.get("metadata"), doc.get("run_info"), doc.get("scenario")):
            if isinstance(d, dict) and d.get(key) is not None:
                check(type(d[key]) is bool)
                seen.append(d[key])
        if seen:
            check(len(set(seen)) == 1)
            out[key] = seen[0]
    return out


def describe(xs):
    """Linear interpolation at (n-1)p. Never pool percentiles across runs."""
    xs = sorted(x for x in xs if x is not None)
    result = {"count": len(xs)}
    if xs:
        result["avg"] = number(math.fsum(xs) / len(xs))
        for key in PCTS:
            h = (len(xs) - 1) * int(key[1:]) / 100
            low = math.floor(h)
            result[key] = xs[low] + (h - low) * (xs[math.ceil(h)] - xs[low])
    return result


def records(blob):
    groups = Counter()
    good = []
    ids = set()
    warmup = set()
    for line in io.StringIO(blob):
        if not line.strip():
            continue
        item = parse(line)
        meta = item["metadata"]
        check(isinstance(meta, dict))
        phase = meta.get("benchmark_phase")
        key = meta.get("x_request_id")
        if key is not None:
            check(isinstance(key, str) and key.strip() and key not in ids)
            ids.add(key)
        if phase != "profiling":
            groups["warmup" if phase == "warmup" else "other_or_missing_phase"] += 1
            if phase == "warmup" and key is not None:
                warmup.add(key)
            continue
        cancelled = meta.get("was_cancelled", False)
        check(type(cancelled) is bool)
        if cancelled or item.get("error") is not None:
            groups["cancelled" if cancelled else "failed"] += 1
            continue
        point = {"id": key, "start": meta.get("request_start_ns"),
                 "end": meta.get("request_end_ns")}
        metrics = item.get("metrics", {})
        check(isinstance(metrics, dict))
        for k in LAT:
            m = metrics.get(k)
            if m is not None:
                check(isinstance(m, dict))
                point[k] = ms(m["value"], m["unit"])
        good.append(point)
    counts = {k: groups[k] for k in ("warmup", "other_or_missing_phase", "failed", "cancelled")}
    counts["profiling_success"] = len(good)
    counts["missing_ids"] = sum(r["id"] is None for r in good)
    return good, counts, warmup


def row_stats(good):
    return {k: describe(row.get(k) for row in good) for k in LAT}


def read_id_map(path):
    """Read one-to-one pairs captured from the same request and response."""
    pairs = {}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f, strict=True)
        check(next(rows, None) == ["x_request_id", "request_id"])
        for client, server in rows:
            check(client.strip() and server.strip())
            check(client not in pairs and server not in seen)
            pairs[client] = server
            seen.add(server)
    check(pairs)
    return pairs


def join_ledger(path, good, warmup, flags, id_map=None):
    """Match exact request identities, never arrival order or session identity."""
    valid = {}
    bad = 0
    seen = set()
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            obj = parse(line)
            key = obj["request_id"]
            check(isinstance(key, str) and key.strip() and key not in seen)
            seen.add(key)
            status = number(obj["status"], integer=True)
            check(100 <= status < 600)
            if not 200 <= status < 300 or obj.get("error"):
                bad += 1
                continue
            cause = obj.get("cause")
            prompt, cached = obj.get("prompt_tokens"), obj.get("cached_tokens")
            if prompt is not None and cached is not None:
                prompt, cached = number(prompt, integer=True), number(cached, integer=True)
                check(cached <= prompt)
            valid[key] = (cause, prompt, cached)
    total_valid = len(valid)
    if id_map is not None:
        # Never fall back to a coincidentally identical ID in another namespace.
        valid = {client: valid[server] for client, server in id_map.items() if server in valid}
    matched = [r for r in good if r["id"] in valid]
    warm = len(warmup.intersection(valid))
    out = {"ledger_success": total_valid, "ledger_failed": bad,
           "matched_profile_success": len(matched),
           "matched_explicit_warmup": warm,
           "ledger_success_unexplained": total_valid-len(matched)-warm,
           "ledger_success_outside_join": total_valid-len(matched),
           "unmatched_profile_success": len(good)-len(matched)}
    if out["ledger_success_unexplained"]:
        flags.add("ledger_success_outside_known_phases")
    if not good or len(matched) != len(good):
        flags.add("no_complete_profile_id_join")
        return out
    cohorts = defaultdict(list)
    p_total = c_total = measured = 0
    for row in matched:
        cause, p, c = valid[row["id"]]
        group = {"evicted": "evicted", "none": "none"}.get(cause, "other")
        cohorts[group].append(row)
        if p is not None and c is not None:
            p_total += p
            c_total += c
            measured += 1
    out["profiling_cached_pct"] = (100*c_total/p_total
                                   if p_total and measured == len(good) else None)
    out["observed_latency_ms_by_cause"] = {
        label: {"requests": len(rows), **row_stats(rows)} for label, rows in cohorts.items()}
    return out


def timestamp_ns(x, utc):
    stamp = dt.datetime.fromisoformat(x.strip().replace("/", "-").replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        check(utc)
        stamp = stamp.replace(tzinfo=dt.timezone.utc)
    delta = stamp - dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
    return ((delta.days * 86400 + delta.seconds) * 10**6 + delta.microseconds) * 1000


def energy(path, good, utc):
    """Trapezoids clipped to successful profiling traffic, one board, one shared clock."""
    for r in good:
        a, b = r["start"], r["end"]
        check(type(a) is type(b) is int and 10**17 <= a < b < 10**19)
    left = min(r["start"] for r in good)
    right = max(r["end"] for r in good)
    joules = duration = segments = 0
    prev = None
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        cols = [norm(x) for x in next(reader, [])]
        check(cols.count("timestamp") == 1)
        time_col = cols.index("timestamp")
        power = [i for i, x in enumerate(cols) if x in ("powerdraww", "powerw", "watts")]
        check(len(power) == 1)
        devices = [i for i, x in enumerate(cols) if x in ("index", "gpuindex", "uuid", "gpuuuid")]
        identity = None
        for rec in reader:
            if not rec:
                continue
            board = tuple(rec[i].strip() for i in devices)
            if identity is None:
                identity = board
            check(identity == board)
            t = timestamp_ns(rec[time_col], utc)
            w = number(re.sub(r"\s*W$", "", rec[power[0]].strip()))
            if prev:
                p, v = prev
                check(p < t)
                x, y = max(p, left), min(t, right)
                if y > x:
                    check(t - p <= 2_000_000_000)
                    watts = v + (w-v) * ((x-p)+(y-p)) / (2*(t-p))
                    joules += watts * ((y-x)/1e9)
                    duration += y-x
                    segments += 1
            prev = t, w
    check(duration == right-left and segments > 0)
    return {"board_Wh": number(joules/3600), "seconds": duration/1e9, "intervals": segments,
            "window": "first_profile_request_start_to_last_profile_request_end"}


def collect(files, flags, ledger=None, gpu=None, utc=False, id_map=None):
    out = {"metrics_ms": {}, "flags": []}
    best = {}
    for filename in (JSON, CSV):
        if filename not in files:
            continue
        try:
            data = files[filename]
            stats = summary(parse(data) if filename == JSON else csv_metrics(data))
        except (ValueError, TypeError, KeyError, csv.Error, OverflowError, RecursionError):
            flags.add("unreadable_" + filename.split(".")[-1])
            continue
        if not best:
            best = stats
            out["summary_source"] = "json" if filename == JSON else "csv"
        else:
            # JSON is canonical. Do not silently combine rounded values across formats.
            for key in set(best) & set(stats):
                if key in LAT:
                    for field in set(best[key]) & set(stats[key]):
                        if not math.isclose(best[key][field], stats[key][field],
                                            abs_tol=.011, rel_tol=.0001):
                            flags.add("json_csv_disagree")
                elif best[key] != stats[key]:
                    flags.add("json_csv_disagree")
    good, counts, warmup = [], None, set()
    if ROWS in files:
        try:
            good, counts, warmup = records(files[ROWS])
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
            flags.add("unreadable_or_duplicate_records")
    n = best.get("request_count")
    err = best.get("error_request_count")
    if counts is not None:
        out["record_counts"] = counts
        if counts["other_or_missing_phase"]:
            flags.add("unknown_phase")
        if counts["missing_ids"]:
            flags.add("profile_id_missing")
        if n is not None and len(good) != n:
            flags.add("success_count_disagrees")
        if err is not None and counts["failed"] + counts["cancelled"] != err:
            flags.add("error_count_disagrees")
        if counts["failed"] or counts["cancelled"]:
            flags.add("errors_or_cancellations")
        if n is None:
            n = len(good)
        if err is None:
            err = counts["failed"] + counts["cancelled"]
        if good:
            out["from_profiling_records_ms"] = row_stats(good)
            for k in LAT:
                exported = best.get(k, {})
                actual = out["from_profiling_records_ms"][k]
                if "avg" in actual and "avg" in exported and not math.isclose(
                        exported["avg"], actual["avg"], rel_tol=1e-4, abs_tol=.011):
                    flags.add("summary_record_mean_disagrees")
    out["profile_success_count"] = n
    out["profile_error_count"] = err
    out["submission_valid"] = best.get("submission_valid")
    if best.get("submission_valid") is False:
        flags.add("invalid_submission")
    if best.get("was_cancelled") or err:
        flags.add("errors_or_cancellations")
    if best.get("was_cancelled"):
        flags.add("run_cancelled")
    if not n:
        flags.add("no_success_count")
    if err is None:
        flags.add("error_count_unreported")
    for name in LAT:
        dist = best.get(name) or out.get("from_profiling_records_ms", {}).get(name, {})
        out["metrics_ms"][name] = dist
        if not all(k in dist for k in PCTS):
            flags.add(name + "_incomplete")
        if "count" in dist and n is not None and dist["count"] != n:
            flags.add(name + "_coverage")
        if good and any(name not in row for row in good):
            flags.add(name + "_coverage")
    broken = {"success_count_disagrees", "unknown_phase", "error_count_disagrees",
              "invalid_submission", "run_cancelled",
              "summary_record_mean_disagrees",
              "unreadable_or_duplicate_records", "json_csv_disagree"}
    pairs = None
    if id_map is not None:
        try:
            pairs = read_id_map(id_map)
        except (OSError, ValueError, csv.Error):
            flags.add("invalid_id_map")
    if ledger and "invalid_id_map" not in flags:
        try:
            result = join_ledger(ledger, good, warmup, flags, pairs)
            if n is not None:
                result["ledger_success_minus_profile_success"] = result["ledger_success"] - n
            if broken & flags or any(flag.endswith("_coverage") for flag in flags):
                result.pop("observed_latency_ms_by_cause", None)
                result.pop("profiling_cached_pct", None)
            out["prefixwise"] = result
        except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
            flags.add("invalid_ledger")
    if gpu:
        try:
            check(good and not (broken & flags) and not err and
                  "errors_or_cancellations" not in flags)
            out["energy"] = energy(gpu, good, utc)
        except (OSError, ValueError, IndexError, TypeError, OverflowError, csv.Error):
            out["energy"] = None
            flags.add("no_verified_board_window")
    out["flags"] = sorted(flags)
    return out


def files_for(path):
    """Select bounded regular files only. Never unpack a file from an archive."""
    def member(name, size, read):
        check(len(name) <= 8192)
        loc = PurePosixPath(name)
        check(not loc.is_absolute() and ".." not in loc.parts)
        name = loc.name
        if size > LIMIT[name]:
            return str(loc.parent), name, None
        raw = read(size + 1)
        check(len(raw) == size)
        return str(loc.parent), name, raw

    if path.name in LIMIT:
        with path.open("rb") as stream:
            yield member(path.name, path.stat().st_size, stream.read)
    elif path.name.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as archive:
            for z in archive.infolist():
                if PurePosixPath(z.filename).name in LIMIT and not z.is_dir():
                    with archive.open(z) as stream:
                        yield member(z.filename, z.file_size, stream.read)
    elif path.name.lower().endswith(ARCHIVES):
        with tarfile.open(path, "r|*") as archive:
            for m in archive:
                if m.isfile() and PurePosixPath(m.name).name in LIMIT:
                    with archive.extractfile(m) as stream:
                        yield member(m.name, m.size, stream.read)
    else:
        raise ValueError("unknown file")


def inputs(paths):
    seen = set()
    for root in paths:
        if root.is_symlink():
            continue
        if root.is_dir():
            for p in sorted(root.rglob("*")):
                if not (p.name in LIMIT or p.name.lower().endswith(ARCHIVES)):
                    continue
                if not p.is_file() or p.is_symlink() or p.resolve() in seen:
                    continue
                seen.add(p.resolve())
                yield p
        elif root.resolve() not in seen:
            seen.add(root.resolve())
            yield root


def run(args):
    if args.id_map and not args.ledger:
        return {"error": "id_map_requires_ledger"}, 2
    groups, problems, invalid = defaultdict(dict), defaultdict(set), 0
    total = 0
    for p in inputs(args.paths):
        try:
            check(p.is_file())
            source = p.resolve() if p.name not in LIMIT else p.resolve().parent
            for folder, name, raw in files_for(p):
                k = (source, folder)
                if raw is None or total + len(raw) > 256 << 20:
                    problems[k].add("size_limit")
                    groups[k].setdefault(name, None)
                    continue
                total += len(raw)
                if name in groups[k]:
                    problems[k].add("duplicate_member")
                    groups[k][name] = None
                    continue
                try:
                    groups[k][name] = raw.decode("utf-8-sig")
                except UnicodeError:
                    problems[k].add("unreadable_text")
                    groups[k][name] = None
        except (OSError, EOFError, ValueError, RuntimeError, zipfile.BadZipFile, tarfile.TarError):
            invalid += 1
            for k in groups:
                if k[0] == p.resolve():
                    problems[k].add("incomplete_archive")
    results = {}
    if (args.ledger or args.gpu) and len(groups) != 1:
        return {"error": "select_one_profile_directory_for_sidecars"}, 2
    for i, (k, group) in enumerate(groups.items(), 1):
        alias = f"run_{i:03}"
        if args.local_index:
            print(alias, ascii(str(k[0])), ascii(k[1]), file=sys.stderr)
        safe = {k: v for k, v in group.items() if v is not None}
        if {"duplicate_member", "incomplete_archive"} & problems[k]:
            safe.clear()
        results[alias] = collect(safe, problems[k], args.ledger, args.gpu, args.gpu_utc,
                                 id_map=args.id_map)
    output = {"runs": results, "unreadable_inputs": invalid, "scope": "descriptive_only"}
    if not any(any(k in dist for k in ("avg", *PCTS))
               for x in results.values() for dist in x["metrics_ms"].values()):
        return output, 2
    return output, int(bool(invalid) or any(x["flags"] for x in results.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path, help="directories, tarballs, ZIPs or profile files")
    p.add_argument("--local-index", action="store_true", help="print paths on stderr only, keep private")
    p.add_argument("--ledger", type=Path, help="one matching Prefixwise JSONL export")
    p.add_argument("--id-map", type=Path, help="CSV pairing x_request_id with ledger request_id")
    p.add_argument("--gpu", type=Path, help="one matching single-board power CSV")
    p.add_argument("--gpu-utc", action="store_true", help="assert that naive GPU timestamps are UTC")
    args = p.parse_args()
    try:
        output, code = run(args)
        print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
        return code
    except Exception:
        # Input errors must never emit a path, prompt, header, ID or raw exception.
        print('{"error":"could_not_read_inputs"}')
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
