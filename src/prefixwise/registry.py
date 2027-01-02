"""Register and read named exports, not programs. Only the caller chooses a registry; nothing is installed or run."""

import os
import re
from contextlib import contextmanager, suppress
from pathlib import Path

from . import accelerator, execution, generation, repeated, trace_file as trace
from .durations import duration
from .trace_file import TraceFileError, _regular

_APP = re.compile(r"[a-z][a-z0-9-]{0,62}")
_FILE = "trace.jsonl"
_MAX_ENTRIES = 256


@contextmanager
def _directory(name, parent=None):
    # Pin each directory while accessing children. A replacement symlink must not redirect an open.
    if not hasattr(os, "O_NOFOLLOW") or os.scandir not in os.supports_fd or os.open not in os.supports_dir_fd:
        raise TraceFileError("registered exports require directory descriptors and no-follow opens")
    if parent is None:
        name = os.fsdecode(name)
        # A trailing slash or /. would follow a directory symlink before O_NOFOLLOW.
        if not name or "\0" in name or not str(Path(name)).strip("/"):
            raise TraceFileError("provide a dedicated registry directory")
        name = Path(name)
    try:
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        try:
            yield fd
        finally:
            os.close(fd)
    except OSError:
        raise TraceFileError("cannot access registry: check the directory, app and regular trace.jsonl file") from None


def _apps(root):
    with os.scandir(root) as entries:
        for i, entry in enumerate(entries):
            if i >= _MAX_ENTRIES:
                raise TraceFileError(f"registry has more than {_MAX_ENTRIES} entries")
            if _APP.fullmatch(entry.name) and entry.is_dir(follow_symlinks=False):
                yield entry.name


def _registered(folder):
    # Require the literal name even on a case-insensitive filesystem. Never select among several files.
    with os.scandir(folder) as entries:
        first = next(entries, None)
        return (first is not None and first.name == _FILE and next(entries, None) is None
                and _regular(first.stat(follow_symlinks=False)))


def discover(registry: str | os.PathLike) -> list[str]:
    """List registered names in this directory only. Does not read or validate trace contents."""
    names = []
    with _directory(registry) as root:
        for app in _apps(root):
            with _directory(app, root) as folder:
                if _registered(folder):
                    names.append(app)
    return sorted(names)


def _check_app(app, option):
    if not isinstance(app, str) or not _APP.fullmatch(app):
        raise TraceFileError(f"{option} takes a lowercase name matching {_APP.pattern}")


def _register(registry, app, lines):
    """Publish only a finished, validated export. The operator controls the registry directory."""
    _check_app(app, "--register")
    with _directory(registry) as root:
        raw = bytearray()
        for line in lines:
            if len(raw) + len(line) > trace.MAX_BYTES:
                raise TraceFileError(f"export exceeds {trace.MAX_BYTES:,} bytes; select a shorter window")
            raw.extend(line)
        trace.load_bytes(bytes(raw))
        try:
            os.mkdir(app, 0o700, dir_fd=root)
        except FileExistsError:
            raise TraceFileError("name already in use; choose a new --register name") from None
        try:
            # Include the new name in the registry limit. No trace is discoverable yet.
            if app not in set(_apps(root)):
                raise TraceFileError("cannot verify new app directory")
            with _directory(app, root) as folder:
                staged = ".pending"
                fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=folder)
                try:
                    with os.fdopen(fd, "wb") as out:
                        out.write(raw)
                    # Unlike rename, link cannot replace an existing destination. Readers
                    # skip the directory until only the single, unlinked trace remains.
                    os.link(staged, _FILE, src_dir_fd=folder, dst_dir_fd=folder, follow_symlinks=False)
                finally:
                    os.unlink(staged, dir_fd=folder)
        except Exception:
            with suppress(OSError):  # only remove our empty directory, never its contents
                os.rmdir(app, dir_fd=root)
            raise


class AppNotFound(TraceFileError):
    """The registry has no app directory with this name."""


def _load(registry, app, *, show_tool_names):
    _check_app(app, "--app")
    with _directory(registry) as root:
        if app not in set(_apps(root)):
            raise AppNotFound("app not registered; check --registry and run prefixwise discover")
        with _directory(app, root) as folder:
            if not _registered(folder):
                raise TraceFileError("an app directory must contain only one regular, unlinked trace.jsonl file")
            try:
                raw = trace._read_regular(_FILE, dir_fd=folder)
            except OSError:
                raise TraceFileError("cannot read trace.jsonl; register a finished regular file without links") from None
    return trace.load_bytes(raw, show_tool_names=show_tool_names)


def app_report(registry: str | os.PathLike, app: str, view: str = "observe", *,
               gpu_csv: str | os.PathLike | None = None, show_tool_names: bool = False) -> dict:
    """Read one export. Return the same data as describe, doctor, observe or diagnose --json.

    TraceFileError for a bad registration or unreadable input. An abstention is a valid result.
    """
    if view not in ("describe", "doctor", "observe", "diagnose"):
        raise ValueError("unknown app view")
    if gpu_csv is not None and view not in ("observe", "diagnose"):
        raise TraceFileError("--gpu-csv requires observe or diagnose")
    if show_tool_names and view != "diagnose":
        raise TraceFileError("--show-tool-names requires diagnose")
    loaded = _load(registry, app, show_tool_names=show_tool_names)
    return _report(loaded, app, view, gpu_csv)


def diagnose_file(path: str | os.PathLike, *, gpu_csv: str | os.PathLike | None = None,
                  show_tool_names: bool = False) -> dict:
    """Diagnose one finished export without registering it or disclosing its path."""
    try:
        raw = trace._read_regular(path)
    except FileNotFoundError:
        raise TraceFileError("trace file not found; check the path") from None
    except (AttributeError, OSError, ValueError):
        raise TraceFileError("expected a finished regular trace file without links") from None
    loaded = trace.load_bytes(raw, show_tool_names=show_tool_names)
    return _report(loaded, "file", "diagnose", gpu_csv)


def diagnose_bytes(raw: bytes) -> dict:
    """Diagnose one export held in memory, as diagnose_file does one on disk: the same report, labelled "file".

    Nothing is kept or written, and tool names stay hidden. TraceFileError for input that is not one finished
    export, or is over the size or record limits."""
    loaded = trace.load_bytes(raw)
    return _report(loaded, "file", "diagnose", None)


def _report(loaded, app, view, gpu_csv):
    review, usage = trace.review_with_usage(loaded)
    graph = trace.graph(loaded)
    requests = review["requests"]
    report = {"app": app, "source": loaded["source"], "graph": graph, "requests": requests}
    if view == "describe":
        return report
    if view == "doctor":
        notes = [note for note in review["notes"] if note not in (trace.RANKED_TEXT, trace.SCOPE_TEXT)]
        if review["status"] == trace.REVIEW:
            notes.append("Verdicts mark tokens avoidable. Run diagnose to see the causes and what to test.")
        return dict(report, status=review["status"], notes=notes, measured=usage["measured"])
    measurements = execution.analyze(loaded, include_agent_findings=view == "diagnose")
    if gpu_csv is not None:
        measurements["accelerator"] = accelerator.summarize(gpu_csv)
    if view == "observe":
        del measurements["findings"]
        return dict(report, usage=usage, **measurements)
    return {"app": app, "source": loaded["source"], "graph": graph, "review": review, **measurements}


def _time(ns):
    return duration(ns, minutes=True)


def _measurements(report, verbose):
    for finding in report.get("findings", []):
        yield finding["what"]
        if finding["next"]:
            yield f"  Next: {finding['next']}"

    w = report["workload"]
    if report["source"] == "ledger":
        yield f"Workload: {trace._n(w['records'], 'ledger call')}."
    else:
        yield (f"Workload: {trace._n(w['records'], 'span')}, "
               f"{trace._n(w['model_calls'], 'model operation')} (not deduplicated).")
    for op, count in sorted(w["operations"].items(), key=lambda item: -item[1]):
        t = report["latency"]["operations"][op]
        timing = "no successful calls to time" if t["failed"] == count else "latency unknown"
        if t["samples"]:
            timing = f"p50 {_time(t['p50'])}, p95 {_time(t['p95'])}"
            if verbose:
                timing += f", p99 {_time(t['p99'])}"
        yield f"  {op}: {count:,}; {timing} ({t['samples']:,} timed)"
        if t["samples"] != count:
            yield f"    Left out: {t['missing']:,} missing, {t['invalid']:,} invalid, {t['failed']:,} failed."

    observed = report["observations"]
    if grades := observed.get("embedding_grades"):
        yield (f"Reported correct: {grades['true']:,} of {trace._n(grades['graded'], 'graded embedding span')} "
               f"({grades['records']:,} total). Spans may repeat; not task success.")
    if cpu := observed.get("process_cpu_ns"):
        yield (f"Process CPU: p50 {_time(cpu['p50'])}, p95 {_time(cpu['p95'])} "
               f"({cpu['samples']:,} of {trace._n(cpu['server_roots'], 'server root')}). Can exceed wall time.")
    if pricing := observed.get("pricing"):
        yield f"Recorded cost on {pricing['priced']:,} of {trace._n(pricing['eligible'], 'eligible cache-review call')}."
    if retry := observed.get("retry_replay"):
        yield (f"Retry/replay flagged on {retry['flagged']:,} of {trace._n(retry['judged'], 'call')} with verdicts. "
               "Not a count of retry attempts.")

    if phases := observed.get("generation"):
        yield from generation.render(phases, verbose)
    if matches := observed.get("repeated"):
        yield from repeated.render(matches, verbose)
    if gpu := report.get("accelerator"):
        yield from accelerator.render(gpu, verbose)

    e = report["execution"]
    if not e["parents"]:
        yield "Sibling overlap unknown: no linked children."
        return
    widths = e["widths"]
    if len(widths) == 1:
        yield f"Direct children: {trace._n(e['parents'], 'parent')} with {widths[0]['width']:,} each."
    else:
        yield f"Direct children: {e['linked_children']:,} across {e['parents']:,} parents."
        if verbose:
            yield "  Children per parent: " + ", ".join(f"{d['width']} on {d['parents']:,}" for d in widths)
    if e["unknown_groups"]:
        yield "  Comparison requires reliable links and complete, positive, contained timings on nonfailed spans."
    if not e["comparable_groups"]:
        if e["sibling_groups"]:
            yield f"Sibling overlap unknown: no comparable timing for {trace._n(e['sibling_groups'], 'group')}."
        else:
            yield "Sibling overlap unknown: no parent with two or more children."
        return
    if verbose or not report.get("findings") or len(e["by_operation"]) > 1 or e["unknown_groups"]:
        yield (f"Groups on the recorded timeline: {e['serial_groups']:,} without overlap, "
               f"{e['overlap_groups']:,} overlapping, {e['mixed_groups']:,} mixed, {e['unknown_groups']:,} unknown.")
    for op, cohort in e["by_operation"].items():
        if reply := cohort["reply_exposure"]:
            share = reply["overlap_ns"] / reply["reply_ns"]
            yield (f"  {op}: recorded spans overlapped {share:.2%} of accumulated reply wait "
                   f"({reply['requests']:,} replies in {trace._n(reply['groups'], 'group')}). Not a speedup estimate.")
    if verbose:
        yield (f"  Peak simultaneous siblings: {e['peak_siblings']:,}; "
               f"p95 time covered by children per comparable group: {_time(e['union_ns']['p95'])}.")
        if reply := e["reply_exposure"]:
            yield (f"  Child time weighted by outstanding replies: {reply['overlap_ns']:,} of "
                   f"{reply['reply_ns']:,} request-ns ({reply['requests']:,} replies in {reply['groups']:,} groups).")
    yield "Span times do not establish clock alignment or dependencies."


def render(view: str, report: dict, verbose: bool) -> str:
    if view == "discover":
        names = report["apps"]
        lines = [f"Registered exports: {len(names)}"] if verbose else []
        return "\n".join(lines + (names or ["No registered exports. Expected <app>/trace.jsonl."]))
    g = report["graph"]
    lines = [f"{report['app']}: {report['source']} export, {trace._n(g['records'], 'record')} (offline)"]
    if view in ("observe", "diagnose"):
        lines.extend(_measurements(report, verbose))
    if verbose:
        lines.append(trace.render_graph(report))
    n = report["review"]["requests"] if view == "diagnose" else report["requests"]
    if view in ("observe", "diagnose"):
        lines.append(f"Prompt cache: {trace._n(n['read'], 'call')} reviewed; {n['judged']:,} with verdicts.")
    else:
        lines.append(f"Calls reviewed for prompt caching: {n['read']:,}; with verdicts: {n['judged']:,}.")
    if view == "describe" and not verbose:
        lines.extend(f"  {node['layer']} / {node['operation']}: {node['count']:,} ({node['evidence']})"
                     for node in g["nodes"])
    if not verbose and view != "describe":
        lines.extend(f"  {gap['what']}: {gap['count']:,}" for gap in g["gaps"])
    if view == "diagnose":
        lines.append(trace.render_review(report["review"], show_codes=True))
    if view == "doctor":
        lines += [f"Cache review: {report['status'].upper()}. Paired usage: {trace._n(report['measured'], 'call')}.",
                  *report["notes"]]
    if view == "observe":
        u = report["usage"]
        lines.append(f"Paired usage: {u['measured']:,} of {trace._n(n['read'], 'reviewed call')}.")
        if u["measured"]:
            lines.append(f"On those calls: {u['prompt_tokens']:,} input tokens, {u['cached_tokens']:,} cached, "
                         f"{u['uncached_tokens']:,} uncached.")
        else:
            lines.append("No paired usage. Token totals unknown.")
    if verbose and view in ("observe", "describe"):
        lines.extend(f"  {text}: {n[key]:,}" for key, text in trace.LEFT_OUT.items() if n[key])
    return "\n".join(lines)
