"""The Prefixwise HTTP API, version 1 (docs/API.md).

Every number comes from prefixwise.metrics, the same definitions the CLI uses.
Served by `prefixwise serve` under /api/v1, behind the same keys as the proxy: each
route needs one scope (prefixwise.auth.ROUTES). Responses are JSON; errors are
{"error": {"message": ...}} with a 4xx or 5xx.

    GET  /api/v1/apps                          names registered with this server (opt-in)
    GET  /api/v1/apps/{app}/observe            measurements for one registered export
    GET  /api/v1/apps/{app}/diagnose           the diagnosis of one registered export
    GET  /api/v1/metrics                       the catalog: metrics, dimensions, filters
    GET  /api/v1/summary                       every metric, whole ledger or a window
    GET  /api/v1/breakdown?by=cause            metrics per group
    GET  /api/v1/timeseries?bucket=day         metrics per day or hour
    GET  /api/v1/requests                      request rows, newest first, paginated
    GET  /api/v1/requests/{request_id}         one request
    GET  /api/v1/sessions/{session_id}/turns   one session, turn by turn (latest: the most recent)
    GET  /api/v1/fixes                         fixes ranked by what they would save
    GET  /api/v1/findings                      the plain-English report, as data
    GET  /api/v1/prices                        the price table behind the dollars
    POST /api/v1/tasks                         task_id, success and optional source: record an outcome
    POST /api/v1/ingest                        {"records": [...]}: turn records from an edge (prefixwise.transport)
    POST /api/v1/copies                        a gateway's copies of its calls, on collect (prefixwise.intake)
    POST /api/v1/explain                       {"previous", "current"}: why would it miss?
    POST /api/v1/diagnose                      {"trace": "<export>"}: the diagnosis of one export sent in the body

Common query parameters: `metrics=a,b` (default: a standard set), `since`/`until`
(unix seconds, or a duration back from now such as 24h or 7d), and equality
filters on cause, session, agent, model, provider, task, api, error.
"""

from __future__ import annotations

import time
from urllib.parse import parse_qs

from . import metrics
from .fixes import recommend

VERSION = "v1"
PREFIX = "/api/v1"
APPS = PREFIX + "/apps"
MAX_PAGE = 1000


class ApiError(ValueError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _time(value: str | None, name: str) -> float | None:
    """Unix seconds, or a duration back from now (30m, 24h, 7d, 2w)."""
    v = (value or "").strip().lower()
    if not v:
        return None
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}
    try:
        if v[-1] in units:
            return time.time() - float(v[:-1]) * units[v[-1]]
        return float(v)
    except ValueError:
        raise ApiError(400, f"{name} must be unix seconds or a duration like 24h, not {value!r}") from None


def _params(query: str) -> dict[str, str]:
    return {k: v[-1] for k, v in parse_qs(query, keep_blank_values=True).items()}


def _common(p: dict) -> dict:
    names = [n for n in p.get("metrics", "").split(",") if n] or None
    filters = {k: p[k] for k in metrics.FILTERS if k in p}
    return {"metrics": names, "filters": filters, "since": _time(p.get("since"), "since"),
            "until": _time(p.get("until"), "until")}


def _limit(p: dict, default: int) -> int:
    try:
        n = int(p.get("limit", default))
    except ValueError:
        raise ApiError(400, "limit must be an integer") from None
    return max(1, min(n, MAX_PAGE))


# What GET /api/v1 lists: the read endpoints below, in the order a reader would try them.
ENDPOINTS = ("/summary", "/findings", "/fixes", "/breakdown?by=cause", "/timeseries?bucket=day", "/requests",
             "/requests/<id>", "/sessions/latest/turns", "/sessions/<id>/turns", "/metrics", "/prices")


def _apps(proxy, sub, query, org):
    from . import registry

    if proxy.registry is None:
        return 404, _err("trace registry not enabled")
    if not proxy.auth.configured or org is not None:
        return 403, _err("an unbound reader is required")
    if query:
        return 400, _err("this endpoint takes no query parameters")
    if sub == "/apps":
        try:
            return 200, {"apps": registry.discover(proxy.registry)}
        except registry.TraceFileError:
            return 503, _err("trace registry unavailable")
    parts = sub.split("/")
    if len(parts) == 4 and parts[3] in ("observe", "diagnose"):
        return _named_app(proxy.registry, parts[2], parts[3])
    return 404, _err("unknown trace endpoint")


def _named_app(root, app, view):
    from . import registry

    try:
        registry._check_app(app, "app")
    except registry.TraceFileError:
        return 400, _err("invalid app name")
    try:
        return 200, registry.app_report(root, app, view)
    except registry.AppNotFound:
        return 404, _err("app not registered")
    except registry.TraceFileError:
        return 422, _err("cannot read registered trace")


def get(proxy, path: str, query: str, org: str | None = None) -> tuple[int, dict]:
    """Answer a GET under /api/v1. Returns (status, JSON payload). org: the caller's key is bound to this org
    (prefixwise.auth): rows are those of that org only."""
    sub = path[len(PREFIX):].rstrip("/") or "/"
    if sub == "/apps" or sub.startswith("/apps/"):
        return _apps(proxy, sub, query, org)
    led = proxy.ledger
    p = _params(query)
    if org is not None:
        p["org"] = org  # (an org= naming another was refused before: auth.check_org)
    try:
        if sub == "/":
            endpoints = [PREFIX + e for e in ENDPOINTS]
            if proxy.registry is not None and proxy.auth.configured and org is None:
                endpoints.append(APPS)
                endpoints.append(APPS + "/<app>/observe")
                endpoints.append(APPS + "/<app>/diagnose")
            return 200, {"version": VERSION, "endpoints": endpoints}
        if sub == "/metrics":
            return 200, {"version": VERSION, "metrics": metrics.catalog(),
                         "dimensions": sorted(metrics.DIMENSIONS), "filters": sorted(metrics.FILTERS)}
        if sub == "/summary":
            c = _common(p)
            names = c.pop("metrics") or [m.name for m in metrics.CATALOG]
            rows = metrics.query(led, names, **c)
            return 200, {"summary": rows[0] if rows else {n: None for n in names}}
        if sub in ("/breakdown", "/timeseries"):
            by = p.get("by", "cause") if sub == "/breakdown" else p.get("bucket", "day")
            if sub == "/timeseries" and by not in ("day", "hour"):
                raise ApiError(400, "bucket must be day or hour")
            c = _common(p)
            rows = metrics.query(led, c.pop("metrics"), by=by, order=p.get("order"),
                                 limit=_limit(p, MAX_PAGE), **c)
            return 200, {"by": by, "rows": rows}
        if sub == "/requests":
            return 200, _requests(led, p)
        if sub.startswith("/requests/"):
            row = led.get_request(sub[len("/requests/"):])
            if row is None or (org is not None and row.get("org") != org):
                return 404, _err("unknown request id (or not recorded yet)")
            return 200, {"request": row}
        if sub.startswith("/sessions/") and sub.endswith("/turns"):
            sid = sub[len("/sessions/"):-len("/turns")]
            if sid == "latest":
                sid = led.latest_session(org=org)
            turns = led.turns(sid, since=_time(p.get("since"), "since"), org=org) if sid else []
            if not turns:
                return 404, _err("no such session (or nothing recorded yet)")
            return 200, {"session_id": sid, "turns": turns}
        if sub == "/fixes":
            return 200, recommend(led)
        if sub == "/findings":
            from .findings import findings
            return 200, {"findings": findings(led, since=_time(p.get("since"), "since"),
                                              until=_time(p.get("until"), "until"), prices=proxy.prices)}
        if sub == "/prices":
            return 200, {"as_of": proxy.prices.as_of, "sources": proxy.prices.sources,
                         "models": proxy.prices.models}
        return 404, _err(f"no such endpoint: {path}")
    except ApiError as exc:
        return exc.status, _err(str(exc))
    except ValueError as exc:  # unknown metric / dimension / filter
        return 400, _err(str(exc))


def _requests(led, p: dict) -> dict:
    """Request rows, newest first. `before` (a row id from next_before) pages back."""
    filters = {k: p[k] for k in metrics.FILTERS if k in p}
    where, args = metrics._where(filters, _time(p.get("since"), "since"), _time(p.get("until"), "until"))
    if "before" in p:
        try:
            before = int(p["before"])
        except ValueError:
            raise ApiError(400, "before must be an integer row id") from None
        where += (" AND" if where else " WHERE") + " id < ?"
        args.append(before)
    limit = _limit(p, 100)
    with led.reader() as conn:
        cur = conn.execute(f"SELECT * FROM entries{where} ORDER BY id DESC LIMIT ?", (*args, limit + 1))
        names = [d[0] for d in cur.description]
        rows = [dict(zip(names, r)) for r in cur.fetchall()]
    more = len(rows) > limit
    rows = rows[:limit]
    return {"requests": rows, "next_before": rows[-1]["id"] if more and rows else None}


def post(proxy, path: str, body, org: str | None = None) -> tuple[int, dict]:
    """Answer a POST under /api/v1. org: the caller's key is bound to this org (prefixwise.auth): records that name
    no org get it, and a batch with a record naming another is refused whole (auth.AuthError)."""
    sub = path[len(PREFIX):].rstrip("/")
    if not isinstance(body, dict):
        return 400, _err("body must be a JSON object")
    if sub == "/tasks":
        from .ledger import TASK_SOURCES

        if org is not None:
            return 403, _err("task outcomes require ledger-wide access")
        # As before, ignore extensions. In particular, a field named replace never authorizes a correction.
        task_id, success, source = body.get("task_id"), body.get("success"), body.get("source")
        if (not isinstance(task_id, str) or not task_id.strip() or not isinstance(success, bool)
                or ("source" in body and source not in TASK_SOURCES)):
            return 400, _err("expected task_id, boolean success and optional source: test, ticket or human")
        try:
            proxy.ledger.set_task_outcome(task_id, success, source=source)
        except ValueError:
            return 409, _err("conflicting task outcome; no change recorded")
        if source is not None:
            return 200, {"ok": True, "success": success, "source": source}
        return 200, {"ok": True, "task_id": task_id, "success": success}
    if sub == "/ingest":
        from .records import RecordError

        collector = getattr(proxy, "collector", None)
        if collector is None or getattr(collector, "remote", False):
            return 404, _err("this is an edge, not a collector: its records go to "
                             f"{getattr(collector, 'url', 'the collector')}; POST there")
        try:
            return 200, collector.ingest_many(body.get("records"), org=org)
        except RecordError as exc:
            return 400, _err(str(exc))
    if sub == "/check/scenario":  # prefixwise check: name the scenario requests without a session id join
        if not getattr(proxy, "check_mode", False):
            return 404, _err("scenarios are named only under prefixwise check")
        name = body.get("name")
        if not isinstance(name, str) or not name.strip() or len(name) > 200:
            return 400, _err('expected {"name": "<scenario, up to 200 characters>"}')
        proxy.default_session = name.strip()
        return 200, {"ok": True, "scenario": proxy.default_session}
    if sub == "/diagnose":
        return _diagnose_trace(body)
    if sub == "/explain":
        from .explain import Turn, explain_pair

        prev, curr = body.get("previous"), body.get("current")
        if not isinstance(curr, dict) or (prev is not None and not isinstance(prev, dict)):
            return 400, _err('expected {"previous": <request body>, "current": <request body>}')
        usage = body.get("current_usage")
        result = explain_pair(Turn(body=prev) if prev else None,
                              Turn(body=curr, usage=usage if isinstance(usage, dict) else None),
                              provider=body.get("provider"))
        return 200, {"explanation": result.to_dict()}
    return 404, _err(f"no such endpoint: {path}")


def _diagnose_trace(body: dict) -> tuple[int, dict]:
    """POST /api/v1/diagnose: the offline diagnosis of one export the caller holds, as `prefixwise diagnose FILE
    --json` gives it. Only the trace itself is taken, never a path or a name; it is read in memory, within the
    offline reader's limits, and not kept. Errors name no path and repeat nothing of the trace."""
    from . import registry, trace_file

    if set(body) != {"trace"} or not isinstance(body["trace"], str):
        return 400, _err('expected {"trace": "<one OTLP JSON or JSONL export, as text>"} and nothing else')
    try:
        raw = body["trace"].encode("utf-8")
    except UnicodeEncodeError:
        return 400, _err("the trace must be UTF-8 text")
    if len(raw) > trace_file.MAX_BYTES:
        return 413, _err(f"the trace is larger than {trace_file.MAX_BYTES:,} bytes; export a shorter window")
    try:
        return 200, registry.diagnose_bytes(raw)
    except registry.TraceFileError:
        return 422, _err("cannot read the trace: expected one finished OTLP JSON or JSONL export, of one scope, "
                         "within the record limit")


def _err(message: str) -> dict:
    return {"error": {"message": message}}
