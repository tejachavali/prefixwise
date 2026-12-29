"""Register and read named exports, not programs. Only the caller chooses a registry; nothing is installed or run."""

import os
import re
import stat
from contextlib import contextmanager, suppress
from pathlib import Path

from . import trace_file as trace
from .trace_file import TraceFileError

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


def _regular(info):
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1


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


def _load(registry, app):
    _check_app(app, "--app")
    with _directory(registry) as root:
        if app not in set(_apps(root)):
            raise TraceFileError("app not registered; check --registry and run prefixwise discover")
        with _directory(app, root) as folder:
            if not _registered(folder):
                raise TraceFileError("an app directory must contain only one regular, unlinked trace.jsonl file")
            fd = os.open(_FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
            with os.fdopen(fd, "rb") as stream:
                before = os.fstat(fd)
                if not _regular(before):
                    raise TraceFileError("expected a regular trace.jsonl without links")
                raw = stream.read(trace.MAX_BYTES + 1)
                after = os.fstat(fd)
                if before.st_ctime_ns != after.st_ctime_ns or len(raw) != min(before.st_size, trace.MAX_BYTES + 1):
                    raise TraceFileError("trace.jsonl changed while being read; register a finished export")
    return trace.load_bytes(raw)


def app_report(registry: str | os.PathLike, app: str, view: str = "observe") -> dict:
    """Read one export. Return the same data as describe, doctor, observe or diagnose --json.

    TraceFileError for a bad registration or unreadable input. An abstention is a valid result.
    """
    if view not in ("describe", "doctor", "observe", "diagnose"):
        raise ValueError("unknown app view")
    loaded = _load(registry, app)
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
    if view == "observe":
        return dict(report, usage=usage)
    return {"app": app, "source": loaded["source"], "graph": graph, "review": review}


def render(view: str, report: dict, verbose: bool) -> str:
    if view == "discover":
        names = report["apps"]
        lines = [f"Registered exports: {len(names)}"] if verbose else []
        return "\n".join(lines + (names or ["No registered exports. Expected <app>/trace.jsonl."]))
    g = report["graph"]
    lines = [f"{report['app']}: {report['source']} export, {g['records']:,} records (offline)"]
    if verbose:
        lines.append(trace.render_graph(report))
    n = report["review"]["requests"] if view == "diagnose" else report["requests"]
    lines.append(f"Model calls reviewed: {n['read']:,}; with verdicts: {n['judged']:,}.")
    if view == "describe" and not verbose:
        lines.extend(f"  {node['layer']} / {node['operation']}: {node['count']:,} ({node['evidence']})"
                     for node in g["nodes"])
    if not verbose and view != "describe":
        lines.extend(f"  {gap['what']}: {gap['count']:,}" for gap in g["gaps"])
    if view == "diagnose":
        lines.append(trace.render_review(report["review"], show_codes=True))
    if view == "doctor":
        lines += [f"Cache review: {report['status'].upper()}. Paired usage: {report['measured']:,} calls.",
                  *report["notes"]]
    if view == "observe":
        u = report["usage"]
        lines.append(f"Paired usage: {u['measured']:,} of {n['read']:,} reviewed calls.")
        if u["measured"]:
            lines.append(f"On those calls: {u['prompt_tokens']:,} input tokens, {u['cached_tokens']:,} cached, "
                         f"{u['uncached_tokens']:,} uncached.")
        else:
            lines.append("No paired usage. Token totals unknown.")
    if verbose and view in ("observe", "describe"):
        lines.extend(f"  {text}: {n[key]:,}" for key, text in trace.LEFT_OUT.items() if n[key])
    return "\n".join(lines)
