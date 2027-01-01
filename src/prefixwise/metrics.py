"""Every Prefixwise metric, defined once (docs/DATA.md).

The ledger stores facts per request; this module turns them into metrics. The CLI,
the HTTP API and exports all call `query`; none computes its own numbers. The
catalog is data, so it can be served and read by people and tools alike.

Rules:
- Token, cost and cause metrics count requests that got a verdict (`error IS NULL`).
  Failed requests (upstream error, cut-off stream) count only in requests_failed and
  error_rate.
- A ratio over a group is a ratio of sums, never a mean of per-request ratios.
- Dollars cover priced requests only; `requests_priced` says how many.
"""

from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass

from .ledger import TASK_SOURCES, read_only

OK = "error IS NULL"
PLACEMENT = f"{OK} AND cause IN ('routing_miss', 'evicted')"


@dataclass(frozen=True)
class Metric:
    name: str
    unit: str
    description: str
    sql: str | None = None  # an aggregate over the group's rows
    ratio: tuple[str, str] | None = None  # numerator, denominator: other metrics' names
    percentile: tuple[str, float] | None = None  # column, q
    task: bool = False  # computed over the group's requests that belong to resolved tasks


CATALOG: tuple[Metric, ...] = (
    Metric("requests", "{request}", "Requests that got a verdict.", f"SUM(CASE WHEN {OK} THEN 1 ELSE 0 END)"),
    Metric("requests_failed", "{request}", "Requests with no verdict: upstream error, cut-off stream, no usage.",
           f"SUM(CASE WHEN NOT ({OK}) THEN 1 ELSE 0 END)"),
    Metric("requests_all", "{request}", "Every request seen.", "COUNT(*)"),
    Metric("error_rate", "1", "requests_failed / requests_all.", ratio=("requests_failed", "requests_all")),
    Metric("prompt_tokens", "{token}", "Prompt (input) tokens, cached ones included.",
           f"COALESCE(SUM(CASE WHEN {OK} THEN prompt_tokens END), 0)"),
    Metric("cached_tokens", "{token}", "Prompt tokens read from the cache.",
           f"COALESCE(SUM(CASE WHEN {OK} THEN cached_tokens END), 0)"),
    Metric("uncached_tokens", "{token}", "Prompt tokens neither read from nor written to the cache. "
           "null when any row in the group predates schema 3 (a partial sum would mislead).",
           f"CASE WHEN SUM(CASE WHEN {OK} AND uncached_tokens IS NULL THEN 1 ELSE 0 END) > 0 THEN NULL "
           f"ELSE COALESCE(SUM(CASE WHEN {OK} THEN uncached_tokens END), 0) END"),
    Metric("cache_write_tokens", "{token}", "Prompt tokens written to the cache. null when any row in "
           "the group predates schema 3.",
           f"CASE WHEN SUM(CASE WHEN {OK} AND cache_write_tokens IS NULL THEN 1 ELSE 0 END) > 0 THEN NULL "
           f"ELSE COALESCE(SUM(CASE WHEN {OK} THEN cache_write_tokens END), 0) END"),
    Metric("completion_tokens", "{token}", "Output tokens.",
           f"COALESCE(SUM(CASE WHEN {OK} THEN completion_tokens END), 0)"),
    Metric("cache_hit_rate", "1", "cached_tokens / prompt_tokens.", ratio=("cached_tokens", "prompt_tokens")),
    Metric("avoidable_tokens", "{token}", "Prompt tokens that missed the cache for a reason that was waste: "
           "what a fix would have saved.", f"COALESCE(SUM(CASE WHEN {OK} THEN avoidable_tokens END), 0)"),
    Metric("avoidable_share", "1", "avoidable_tokens / prompt_tokens.", ratio=("avoidable_tokens", "prompt_tokens")),
    Metric("requests_wasteful", "{request}", "Requests whose miss was waste (legit = false).",
           f"SUM(CASE WHEN {OK} AND legit = 0 THEN 1 ELSE 0 END)"),
    Metric("placement_confirmed", "{request}", "Routing misses or evictions marked confirmed by engine events.",
           f"COUNT(CASE WHEN {PLACEMENT} AND evidence GLOB 'confirmed:*' THEN 1 END)"),
    Metric("placement_inferred", "{request}", "Routing misses or evictions marked inferred by the classifier.",
           f"COUNT(CASE WHEN {PLACEMENT} AND evidence GLOB 'inferred:*' THEN 1 END)"),
    Metric("requests_priced", "{request}", "Requests with a known price; the dollar metrics cover these only.",
           f"SUM(CASE WHEN {OK} AND cost IS NOT NULL THEN 1 ELSE 0 END)"),
    Metric("cost_usd", "USD", "Dollars for priced requests.", f"SUM(CASE WHEN {OK} THEN cost END)"),
    Metric("cost_cache_read_usd", "USD", "Dollars for re-reading prompt tokens already in the cache, at the "
           "cache-read rate: the floor a long, well-cached session pays every turn (requests with a cost split).",
           f"SUM(CASE WHEN {OK} THEN cost_cache_read END)"),
    Metric("cost_input_usd", "USD", "Dollars for prompt tokens neither read from nor written to the cache "
           "(requests with a cost split).", f"SUM(CASE WHEN {OK} THEN cost_input END)"),
    Metric("cost_cache_write_usd", "USD", "Dollars for prompt tokens written to the cache "
           "(requests with a cost split).", f"SUM(CASE WHEN {OK} THEN cost_cache_write END)"),
    Metric("cost_output_usd", "USD", "Dollars for output tokens (requests with a cost split).",
           f"SUM(CASE WHEN {OK} THEN cost_output END)"),
    Metric("requests_cost_split", "{request}", "Priced requests whose cost is split by part (recorded "
           "by 0.11.6 or later).", f"SUM(CASE WHEN {OK} AND cost_cache_read IS NOT NULL THEN 1 ELSE 0 END)"),
    Metric("avoidable_cost_usd", "USD", "What the avoidable tokens cost as uncached input rather than "
           "cache reads (priced requests).", f"SUM(CASE WHEN {OK} THEN avoidable_cost END)"),
    Metric("missed_tokens", "{token}", "Prompt tokens sent again because the cache entry had expired, on "
           "requests whose prompt had not changed: what the previous turn had left in the cache, less what "
           "was read all the same. Not waste, so not in avoidable_tokens. Requests with such a figure only "
           "(requests_missed).", f"SUM(CASE WHEN {OK} THEN missed_tokens END)"),
    Metric("missed_cost_usd", "USD", "What those tokens cost above reading them from the cache, before the "
           "cost of anything that would have kept them (priced requests only: requests_missed_priced).",
           f"SUM(CASE WHEN {OK} THEN missed_cost END)"),
    Metric("requests_missed", "{request}", "Requests that carry a missed_tokens figure.",
           f"SUM(CASE WHEN {OK} AND missed_tokens IS NOT NULL THEN 1 ELSE 0 END)"),
    Metric("requests_missed_priced", "{request}", "Of those, the ones with a missed_cost.",
           f"SUM(CASE WHEN {OK} AND missed_cost IS NOT NULL THEN 1 ELSE 0 END)"),
    Metric("instructions_uncached_tokens", "{token}", "OpenAI Responses, GPT-6.2 and later: an estimate of the "
           "top-level instructions' tokens billed uncached on requests whose instructions were the previous turn's "
           "and whose prefix was read, which a leading developer message would have read from the cache. A finding "
           "beside the verdict: avoidable, but not in avoidable_tokens, which belong to the causes. Requests with "
           "the finding only (requests_instructions_uncached).",
           f"SUM(CASE WHEN {OK} THEN instructions_uncached_tokens END)"),
    Metric("instructions_uncached_cost_usd", "USD", "What those tokens cost above reading them from the cache "
           "(priced requests only: requests_instructions_uncached_priced).",
           f"SUM(CASE WHEN {OK} THEN instructions_uncached_cost END)"),
    Metric("requests_instructions_uncached", "{request}", "Requests that carry an instructions_uncached_tokens "
           "figure.", f"SUM(CASE WHEN {OK} AND instructions_uncached_tokens IS NOT NULL THEN 1 ELSE 0 END)"),
    Metric("requests_instructions_uncached_priced", "{request}", "Of those, the ones with an "
           "instructions_uncached_cost.",
           f"SUM(CASE WHEN {OK} AND instructions_uncached_cost IS NOT NULL THEN 1 ELSE 0 END)"),
    Metric("latency_ms_p50", "ms", "Median upstream latency of requests with a verdict (streams: to the "
           "last byte delivered).", percentile=("latency_ms", 0.50)),
    Metric("latency_ms_p95", "ms", "95th percentile upstream latency of requests with a verdict.",
           percentile=("latency_ms", 0.95)),
    Metric("gap_seconds_p50", "s", "Median time since the conversation's previous response, to this request's "
           "send (how long the cache entry had to survive).", percentile=("gap_seconds", 0.50)),
    Metric("ttft_ms_p50", "ms", "Median time to the first bytes of a streamed answer, of requests with a verdict "
           "(by cache: when most of the prompt was read from the cache, and when it was not).",
           percentile=("ttft_ms", 0.50)),
    Metric("ttft_ms_p95", "ms", "95th percentile time to the first bytes of a streamed answer.",
           percentile=("ttft_ms", 0.95)),
    Metric("overhead_ms_p50", "ms", "Median time Prefixwise itself added.", percentile=("overhead_ms", 0.50)),
    Metric("overhead_ms_p95", "ms", "95th percentile time Prefixwise itself added.",
           percentile=("overhead_ms", 0.95)),
    Metric("native_compared", "{request}", "Requests where the provider named its own miss reason "
           "(not counting unavailable or baseline-not-found answers, which are no verdict).",
           f"SUM(CASE WHEN {OK} AND native_reason IS NOT NULL AND native_reason NOT IN "
           "('unavailable', 'previous_message_not_found', 'comparison_response_not_found') THEN 1 ELSE 0 END)"),
    Metric("tasks_resolved", "{task}", "Tasks with a recorded outcome that have requests in the group.", task=True),
    Metric("tasks_successful", "{task}", "Of those, the successful ones.", task=True),
    Metric("tokens_per_successful_task", "{token}", "Prompt + completion tokens on resolved tasks (failed tasks "
           "included) / successful tasks. The number that matters.", task=True),
    Metric("cost_per_successful_task_usd", "USD", "Dollars on resolved tasks / successful tasks; only when every "
           "such request is priced (a partial sum would understate it).", task=True),
)

BY_NAME = {m.name: m for m in CATALOG}
DEFAULT = ("requests", "requests_failed", "prompt_tokens", "cached_tokens", "cache_hit_rate",
           "avoidable_tokens", "avoidable_share", "requests_wasteful", "requests_priced", "cost_usd",
           "avoidable_cost_usd")

# Groupings. Time buckets use the row's recorded time (UTC); rows from before
# 0.3.1 have none and fall in a null bucket.
CACHE_HALF = ("CASE WHEN COALESCE(prompt_tokens, 0) <= 0 THEN NULL "
              "WHEN 2 * COALESCE(cached_tokens, 0) >= prompt_tokens THEN 'hit' ELSE 'miss' END")
DIMENSIONS = {
    "cause": "cause", "session": "session_id", "agent": "agent_id", "model": "model",
    "provider": "provider", "task": "task_id", "api": "api", "status": "COALESCE(status, 200)", "error": "error",
    "divergence": "divergence_role", "detail": "detail", "waited_on": "waited_on",
    # who a request belongs to (GLOSSARY.md: Owner), its own tag (GLOSSARY.md: Tag), and the edge that
    # recorded it: null where nothing named one
    "team": "team", "org": "org", "project": "project", "tag": "tag", "edge": "edge",
    # whether at least half the prompt was read from the cache ("hit") or not ("miss"); null with no prompt tokens
    "cache": CACHE_HALF,
    "day": "strftime('%Y-%m-%d', recorded_at, 'unixepoch')",
    "hour": "strftime('%Y-%m-%dT%H:00Z', recorded_at, 'unixepoch')",
}
FILTERS = {"cause", "session", "agent", "model", "provider", "task", "api", "error", "status", "detail",
           "team", "org", "project", "tag", "edge"}


def catalog() -> list[dict]:
    out = []
    for m in CATALOG:
        d = {k: v for k, v in asdict(m).items() if k in ("name", "unit", "description")}
        d["kind"] = "ratio" if m.ratio else "percentile" if m.percentile else "task" if m.task else "sum"
        out.append(d)
    return out


def _where(filters: dict | None, since: float | None, until: float | None) -> tuple[str, list]:
    clauses, args = [], []
    for k, v in (filters or {}).items():
        if k not in FILTERS:
            raise ValueError(f"cannot filter on {k!r}; filters: {sorted(FILTERS)}")
        if k == "status":
            try:
                v = int(v)
            except (TypeError, ValueError):
                raise ValueError(f"status must be an integer, not {v!r}") from None
        clauses.append(f"{DIMENSIONS[k]} = ?")
        args.append(v)
    if since is not None:
        clauses.append("recorded_at >= ?")
        args.append(since)
    if until is not None:
        clauses.append("recorded_at < ?")
        args.append(until)
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", args


def _interpolate(got: dict | None, q: float) -> float | None:
    """The q-quantile from the two order statistics around it (rank (n-1)q)."""
    if not got:
        return None
    pos = (got["n"] - 1) * q
    lo = int(pos) + 1
    a = got.get(lo)
    b = got.get(min(lo + 1, got["n"]), a)
    return None if a is None else a + (b - a) * (pos - int(pos))


# Same ledger-wide task identity for the resolved subset and the coverage audit.
_TASK_COUNTS = """COUNT(DISTINCT CASE WHEN t.success = 1 THEN t.task_id END),
                  COUNT(DISTINCT t.task_id)"""
_TASK_COST = f"CASE WHEN cost BETWEEN 0 AND {sys.float_info.max} THEN cost END"


def _cost_per_success(cost, successful, priced, requests):
    if not successful or priced != requests:
        return None
    # query() counts only verdicts: an empty set costs zero, a missing sum does not.
    if requests == 0:
        return 0.0
    return cost / successful if cost is not None and math.isfinite(cost) else None


def _task_labels(conn) -> str:
    """The tasks table, not labels on earlier attempts, holds the current result."""
    columns = {r[1] for r in conn.execute("PRAGMA table_info(tasks)")}
    source = "source COLLATE BINARY" if "source" in columns else "NULL"
    return f"""SELECT task_id, success, {source} AS source FROM tasks t
               GROUP BY task_id HAVING COUNT(*) = 1 AND typeof(success) = 'integer' AND success IN (0, 1)
                 AND ({source} IS NULL OR {source} IN {TASK_SOURCES})"""


def outcome_counts(counts: dict) -> list[dict]:
    """Only fixed labels and counts leave either the ledger or trace reader."""
    return [{"status": status, "source": source or "unknown", "tasks": n}
            for success, status in ((1, "success"), (0, "failure"), (None, "unknown"))
            for source in (*TASK_SOURCES, None) if (n := counts.get((success, source)))]


def render_outcomes(rows: list[dict]) -> str:
    return "Task outcomes by source: " + ", ".join(
        f"{r['tasks']:,} {r['status']} ({r['source']})" for r in rows)


def outcomes(ledger, since: float | None = None, until: float | None = None) -> dict:
    """Audit the whole selection, not just the resolved subset in query().

    Read coverage and cost in one SQLite snapshot even while outcomes are being set.
    Count a task once across sessions and providers. A failed call may still have
    been billed, so unlike a failed task it prevents a whole-selection estimate.
    """
    if any(v is not None and not math.isfinite(v) for v in (since, until)):
        raise ValueError("time bounds must be finite")
    if since is not None and until is not None and since >= until:
        raise ValueError("--since must be earlier than --until")
    where, args = _where(None, since, until)
    # Inspect all rows for each ID, including errors and undated historical entries.
    # Group the actual owner tuple (including NULLs), not concatenated labels.
    inside = where.removeprefix(" WHERE ") or "1"
    names = ("requests_all", "requests_failed", "requests_priced", "cost_usd")
    sums = ", ".join(BY_NAME[name].sql for name in names)
    with (read_only(ledger) if isinstance(ledger, str) else ledger.reader()) as conn:
        # A read-only ledger saved before schema 15 may have no ownership columns yet.
        columns = {r[1] for r in conn.execute("PRAGMA table_info(entries)")}
        owner = ", ".join(k for k in ("task_id", "org", "team", "project") if k in columns)
        rows = conn.execute(
            f"""WITH owners AS (
                    SELECT task_id, MIN(CASE WHEN {inside} THEN 1 ELSE 0 END) AS inside
                    FROM entries WHERE task_id IS NOT NULL AND task_id != ''
                    GROUP BY {owner}
                ), scope AS (
                    SELECT task_id, MIN(inside) AS whole, COUNT(*) AS owners FROM owners GROUP BY task_id
                ), selected AS (
                    SELECT NULLIF(task_id, '') AS task_id, error, {_TASK_COST} AS cost FROM entries{where}
                ), totals AS (
                    SELECT COUNT(*) - COUNT(task_id), {sums} FROM selected
                ), labels AS (
                    SELECT s.whole, s.owners, t.success, t.source FROM scope s
                    LEFT JOIN ({_task_labels(conn)}) t ON t.task_id = s.task_id
                    WHERE s.task_id IN (SELECT task_id FROM selected)
                )
                SELECT totals.*, success, source, COUNT(whole), SUM(whole = 0), SUM(owners > 1)
                FROM totals LEFT JOIN labels ON 1 GROUP BY success, source""", args + args).fetchall()
    unassigned, calls, failed, priced, cost = rows[0][:5]
    # Preserve the existing coverage counts of ledger labels. A label shared across
    # owners cannot establish the result or its source for either owner's task.
    counts = {}
    successful = resolved = total = split = mixed = 0
    for *_, ok, source, n, cut, ambiguous in rows:
        total += n
        successful += n if ok == 1 else 0
        resolved += n if ok is not None else 0
        split += cut or 0
        mixed += ambiguous or 0
        counts[ok, source] = n - (ambiguous or 0)
    counts[None, None] = counts.get((None, None), 0) + mixed
    failed, priced = failed or 0, priced or 0
    result = {"since": since, "until": until, "outcomes": outcome_counts(counts),
              "tasks_total": total, "tasks_resolved": resolved,
              "tasks_successful": successful, "tasks_failed": resolved - successful,
              "tasks_unresolved": total - resolved, "tasks_cut": split, "tasks_mixed_scope": mixed,
              "requests_all": calls, "requests_failed": failed, "requests_unassigned": unassigned,
              "requests_priced": priced, "requests_unpriced": calls - failed - priced}
    blockers = [key for key in ("tasks_unresolved", "tasks_cut", "tasks_mixed_scope", "requests_unassigned",
                                "requests_failed", "requests_unpriced") if result[key]]
    if not successful:
        blockers.append("no_success")
    # SQLite may return NULL or infinity for an overflowing SUM.
    if priced and (cost is None or not math.isfinite(cost)):
        cost = None
        blockers.append("cost_overflow")
    result["priced_cost_usd"] = cost
    result["blockers"] = blockers
    result["cost_per_successful_task_usd"] = None if blockers else _cost_per_success(cost, successful, priced, calls)
    return result


def query(ledger, metrics=None, by: str | None = None, filters: dict | None = None,
          since: float | None = None, until: float | None = None, order: str | None = None,
          limit: int | None = None) -> list[dict]:
    """Metrics over the ledger, optionally grouped by one dimension.

    Returns one row per group (one row in total when `by` is None), each with the
    group's key and the requested metrics. Unknown names raise ValueError."""
    names = list(metrics or DEFAULT)
    unknown = [n for n in names if n not in BY_NAME]
    if unknown:
        raise ValueError(f"unknown metrics {unknown}; see the catalog")
    if by is not None and by not in DIMENSIONS:
        raise ValueError(f"cannot group by {by!r}; dimensions: {sorted(DIMENSIONS)}")
    # Ratios need their parts; compute those, report what was asked.
    needed: list[str] = []
    for n in names:
        m = BY_NAME[n]
        for part in (m.ratio or ()):
            if part not in needed:
                needed.append(part)
        if n not in needed:
            needed.append(n)
    sums = [n for n in needed if BY_NAME[n].sql]
    where, args = _where(filters, since, until)
    key = DIMENSIONS[by] if by else "NULL"
    sql = (f"SELECT {key} AS k, COUNT(*)" + "".join(", " + BY_NAME[n].sql for n in sums)
           + f" FROM entries{where} GROUP BY k")
    with ledger.reader() as conn:
        rows = {r[0]: dict(zip(sums, r[2:])) for r in conn.execute(sql, args).fetchall()}
        task_rows: dict = {}
        if any(BY_NAME[n].task for n in needed):
            # A task belongs to a group if it has any request there; its tokens and
            # cost come from the requests that got a verdict.
            for k, tok, ok, resolved, n_req, priced, cost in conn.execute(
                    f"""SELECT e.k, SUM(CASE WHEN e.ok THEN e.prompt_tokens + COALESCE(e.completion_tokens, 0) END),
                               {_TASK_COUNTS}, SUM(e.ok),
                               SUM(CASE WHEN e.ok AND e.cost IS NOT NULL THEN 1 ELSE 0 END),
                               SUM(CASE WHEN e.ok THEN e.cost END)
                        FROM (SELECT {key} AS k, prompt_tokens, completion_tokens, {_TASK_COST} AS cost, task_id,
                                     ({OK}) AS ok FROM entries{where}) e
                        JOIN tasks t ON e.task_id = t.task_id GROUP BY e.k""", args):
                task_rows[k] = {"tasks_resolved": resolved, "tasks_successful": ok,
                                "tokens_per_successful_task": ((tok or 0) / ok) if ok else None,
                                "cost_per_successful_task_usd": _cost_per_success(cost, ok, priced, n_req)}
        samples: dict = {}
        for col, q in {BY_NAME[n].percentile for n in needed if BY_NAME[n].percentile}:
            # Exact, interpolated percentiles computed inside SQLite (window functions):
            # two rows per group come back, never the whole column.
            cond = f"{' AND' if where else ' WHERE'} {OK} AND {col} IS NOT NULL"
            for k, rn, n, v in conn.execute(
                    f"""SELECT k, rn, n, v FROM (
                          SELECT {key} AS k, {col} AS v,
                                 ROW_NUMBER() OVER (PARTITION BY {key} ORDER BY {col}) AS rn,
                                 COUNT(*) OVER (PARTITION BY {key}) AS n
                          FROM entries{where}{cond})
                        WHERE rn = CAST((n - 1) * ? AS INTEGER) + 1
                           OR rn = MIN(CAST((n - 1) * ? AS INTEGER) + 2, n)""", (*args, q, q)):
                samples.setdefault((k, col, q), {"n": n})[rn] = v
    out = []
    for k, vals in rows.items():
        row = {by: k} if by else {}
        for n in names:
            m = BY_NAME[n]
            if m.ratio:
                num, den = vals.get(m.ratio[0]), vals.get(m.ratio[1])
                row[n] = (num / den) if num is not None and den else None
            elif m.percentile:
                row[n] = _interpolate(samples.get((k, *m.percentile)), m.percentile[1])
            elif m.task:
                row[n] = task_rows.get(k, {}).get(n, 0 if n.startswith("tasks_") else None)
            else:
                row[n] = vals.get(n)
            if isinstance(row[n], float) and not math.isfinite(row[n]):
                row[n] = None
        out.append(row)
    if order:
        desc, field = order.startswith("-"), order.lstrip("-")
        present = [r for r in out if r.get(field) is not None]
        present.sort(key=lambda r: r[field], reverse=desc)
        out = present + [r for r in out if r.get(field) is None]  # missing values last
    elif by in ("day", "hour"):
        out.sort(key=lambda r: (r[by] is None, r[by] or ""))
    return out[:limit] if limit else out


def summary(ledger, **kw) -> dict:
    """Every metric in the catalog for the whole ledger (or a filter / time window)."""
    rows = query(ledger, [m.name for m in CATALOG], **kw)
    return rows[0] if rows else {m.name: None for m in CATALOG}


def ttft_by_cache(led, since: float | None = None, until: float | None = None) -> dict:
    """The median time to the first bytes of a streamed answer, when most of its prompt was read from the cache and
    when it was not: {"hit": {"ms": median, "requests": n}, "miss": {...}}, a side with no such request left out;
    {} when no row has one (answers sent whole, older rows)."""
    medians = {r["cache"]: r["ttft_ms_p50"] for r in query(led, ["ttft_ms_p50"], by="cache", since=since, until=until)}
    where, args = _where(None, since, until)
    with led.reader() as conn:
        counts = dict(conn.execute(
            f"SELECT {CACHE_HALF}, COUNT(*) FROM entries{where}"
            f"{' AND' if where else ' WHERE'} {OK} AND ttft_ms IS NOT NULL GROUP BY 1", args).fetchall())
    return {k: {"ms": medians[k], "requests": counts[k]} for k in ("hit", "miss")
            if medians.get(k) is not None and counts.get(k)}
