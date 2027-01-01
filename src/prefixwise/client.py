"""Call the Prefixwise API from Python. See docs/read_client.md and docs/API.md. The token is for Prefixwise, not an inference provider."""

import http.client
import ipaddress
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal, TypedDict
from urllib.parse import urlencode, urlsplit

from .api import PREFIX
from .metrics import FILTERS

_Time = float | str | None
_Filters = Mapping[str, str | int] | None
_Row = dict[str, str | int | float | None]


class Index(TypedDict):
    version: str
    endpoints: list[str]


class Catalog(TypedDict):
    version: str
    metrics: list[dict[str, str]]
    dimensions: list[str]
    filters: list[str]


class Summary(TypedDict):
    summary: dict[str, int | float | None]


class Groups(TypedDict):
    by: str
    rows: list[_Row]


class RequestPage(TypedDict):
    requests: list[_Row]
    next_before: int | None


class RequestDetail(TypedDict):
    request: _Row


class SessionTurns(TypedDict):
    session_id: str
    turns: list[_Row]


class Fixes(TypedDict):
    recommendations: list[dict]
    requests_rewritten_by_fixes: dict[str, int]
    auto_breakpoints: dict | None


class Findings(TypedDict):
    findings: dict


class Prices(TypedDict):
    as_of: str | None
    sources: list[str]
    models: dict


def _segment(identifier: str) -> str:
    # The server collapses slashes but does not unquote path segments. Encoding an
    # unsafe ID would look up a different row. Allow literal URI pchars only.
    if (not isinstance(identifier, str) or identifier in (".", "..")
            or not re.fullmatch(r"[A-Za-z0-9._~!$&'()*+,;=:@-]+", identifier)):
        raise ValueError("expected an ID representable as one literal URL path segment")
    return identifier


def _submission_number(text: str) -> float:
    # parse_constant alone doesn't catch a finite-looking exponent that overflows a float.
    value = float(text)
    if not math.isfinite(value):
        raise ValueError
    return value


def _submission_object(pairs: list) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):  # Duplicate names, including escaped spellings, at any depth.
        raise ValueError
    return obj


def _ack(valid: bool) -> None:
    if not valid:
        raise ValueError("invalid Prefixwise submission response; outcome unknown")


def _ack_count(value) -> int:
    _ack(type(value) is int and value >= 0)  # True is not a count.
    return value


class ClientError(Exception):
    """A failed HTTP request. Never include a response body, credential or query."""

    def __init__(self, status: int):
        self.status = status
        super().__init__(f"Prefixwise API returned HTTP {status}")


class Client:
    """Connect directly to the server origin. No redirects, proxies, saved tokens or automatic retries."""

    def __init__(self, base_url: str, *, token: str, timeout: float = 10):
        url = urlsplit(base_url)
        if (not url.hostname or url.scheme not in ("http", "https") or url.username is not None
                or url.path not in ("", "/") or url.query or url.fragment or url.port == 0
                or any(c.isspace() or ord(c) < 32 for c in base_url)):
            raise ValueError("expected a Prefixwise HTTP(S) origin without credentials, path or query")
        if url.scheme == "http" and url.hostname != "localhost":
            try:
                local = ipaddress.ip_address(url.hostname).is_loopback
            except ValueError:
                local = False
            if not local:
                raise ValueError("use HTTPS for a non-loopback Prefixwise server")
        if (not isinstance(token, str) or not token or not token.isascii()
                or not token.isprintable() or token.strip() != token):
            raise ValueError("expected a nonempty Prefixwise token")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number of seconds")
        self._url, self._token, self._timeout = url, token, timeout

    def _request(self, path, *, data=None, content_type=None, expected_status=200):
        url = self._url
        cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        conn = cls(url.hostname, url.port, timeout=self._timeout)
        if data is not None:
            conn.set_debuglevel(0)  # Never inherit wire logging of the token or submitted bodies.
        headers = {"X-Prefixwise-Token": self._token, "Accept": "application/json"}
        if content_type:
            headers["Content-Type"] = content_type
        try:
            conn.request("GET" if data is None else "POST", PREFIX + path, body=data, headers=headers)
            with conn.getresponse() as response:
                if response.status != expected_status:
                    raise ClientError(response.status)
                if data is not None:
                    return json.loads(response.read().decode("utf-8"), object_pairs_hook=_submission_object,
                                      parse_float=_submission_number, parse_constant=_submission_number)
                return json.loads(response.read())
        finally:
            conn.close()

    def _read(self, path: str, *, metrics: Sequence[str] | None = None, filters: _Filters = None,
              **params: str | float | None) -> Any:
        query = {k: str(v) for k, v in params.items() if v is not None}
        if metrics is not None:
            query["metrics"] = metrics if isinstance(metrics, str) else ",".join(metrics)
        if filters is not None:
            for name, value in filters.items():
                # Unknown query keys are silently ignored by v1. Don't broaden a read by accident.
                if name not in FILTERS or (not isinstance(value, str) and type(value) is not int):
                    raise ValueError("expected a supported equality filter with a string or integer value")
                query[name] = str(value)
        if query:
            path += "?" + urlencode(query)
        try:
            result = self._request(path)
        except http.client.RemoteDisconnected:
            raise
        except (ValueError, RecursionError, http.client.BadStatusLine, http.client.IncompleteRead):
            # Decoder errors and incomplete reads retain the body. Raise outside
            # the handler so callers cannot recover it from the exception chain.
            pass
        else:
            if isinstance(result, dict):
                return result
        raise ValueError("invalid Prefixwise API response")

    def index(self) -> Index:
        """Return the API version and the server's advertised read endpoints."""
        return self._read("")

    def metrics(self) -> Catalog:
        """List metric definitions, grouping dimensions and equality filter names."""
        return self._read("/metrics")

    def summary(self, *, metrics: Sequence[str] | None = None, filters: _Filters = None,
                since: _Time = None, until: _Time = None) -> Summary:
        """Aggregate the selected metrics (default: all) over matching requests."""
        return self._read("/summary", metrics=metrics, filters=filters, since=since, until=until)

    def breakdown(self, by: str = "cause", *, metrics: Sequence[str] | None = None, filters: _Filters = None,
                  since: _Time = None, until: _Time = None, order: str | None = None,
                  limit: int | None = None) -> Groups:
        """Group metrics by one dimension. Use order='-requests' for highest request count first."""
        return self._read("/breakdown", by=by, metrics=metrics, filters=filters, since=since, until=until,
                          order=order, limit=limit)

    def timeseries(self, bucket: Literal["day", "hour"] = "day", *, metrics: Sequence[str] | None = None,
                   filters: _Filters = None, since: _Time = None, until: _Time = None,
                   order: str | None = None, limit: int | None = None) -> Groups:
        """Group metrics by UTC day or hour, oldest first unless ordered explicitly."""
        return self._read("/timeseries", bucket=bucket, metrics=metrics, filters=filters, since=since,
                          until=until, order=order, limit=limit)

    def requests(self, *, filters: _Filters = None, since: _Time = None, until: _Time = None,
                 limit: int | None = None, before: int | None = None) -> RequestPage:
        """Read one page, newest row first. Pass next_before as before until it is None."""
        return self._read("/requests", filters=filters, since=since, until=until, limit=limit, before=before)

    def request(self, request_id: str) -> RequestDetail:
        """Look up a request by its request_id, not the integer row id or a session ID."""
        return self._read(f"/requests/{_segment(request_id)}")

    def session_turns(self, session_id: str = "latest", *, since: _Time = None) -> SessionTurns:
        """Read one session in time order. 'latest' selects the most recent visible session."""
        return self._read(f"/sessions/{_segment(session_id)}/turns", since=since)

    def fixes(self) -> Fixes:
        """Return whole-ledger recommendations ranked by predicted savings; apply nothing."""
        return self._read("/fixes")

    def findings(self, *, since: _Time = None, until: _Time = None) -> Findings:
        """Read the whole-ledger or time-window report as data."""
        return self._read("/findings", since=since, until=until)

    def prices(self) -> Prices:
        """Return the server's price table, date and sources."""
        return self._read("/prices")

    def _post(self, path: str, body: dict | list[dict], *, expected_status: int = 200) -> dict:
        try:
            data = json.dumps(body, allow_nan=False, separators=(",", ":")).encode()
        except (TypeError, ValueError, RecursionError, OverflowError):
            data = None
        if data is None:
            raise ValueError("expected a JSON submission")
        try:
            result = self._request(path, data=data, content_type="application/json", expected_status=expected_status)
            if not isinstance(result, dict) or "error" in result or result.get("ok", True) is not True:
                raise ValueError
            return result
        except (OSError, http.client.HTTPException):
            error: Exception = OSError("Prefixwise submission failed; outcome unknown")
        except (ValueError, RecursionError):
            error = ValueError("invalid Prefixwise submission response; outcome unknown")
        # Raise outside the handler: even a suppressed context could retain a status line or JSON body.
        raise error

    def set_task_outcome(self, task_id: str, success: bool) -> dict:
        """Record or replace a task's outcome."""
        if not isinstance(task_id, str) or not task_id or not isinstance(success, bool):
            raise ValueError("expected a nonempty task id and boolean success")
        result = self._post("/tasks", {"task_id": task_id, "success": success})
        _ack(result.get("ok") is True and result.get("task_id") == task_id and result.get("success") is success)
        return result

    def explain(self, previous: dict | None, current: dict, *, current_usage: dict | None = None) -> dict:
        """Compare request bodies on the server, without calling a provider or writing the ledger."""
        if (not isinstance(current, dict) or (previous is not None and not isinstance(previous, dict))
                or (current_usage is not None and not isinstance(current_usage, dict))):
            raise ValueError("expected request bodies and usage as JSON objects")
        body = {"previous": previous, "current": current}
        if current_usage is not None:
            body["current_usage"] = current_usage
        result = self._post("/explain", body)
        why = result.get("explanation")
        _ack(isinstance(why, dict) and why.get("offline") is (current_usage is None)
             and isinstance(why.get("cause"), str) and bool(why["cause"].strip())
             and isinstance(why.get("provider"), str) and isinstance(why.get("evidence"), str)
             and "legit" in why and (why["legit"] is None or isinstance(why["legit"], bool))
             and "prompt_tokens" in why and "cached_tokens" in why)
        if current_usage is None:
            _ack(why["prompt_tokens"] is None and why["cached_tokens"] is None)
        else:
            _ack(_ack_count(why["cached_tokens"]) <= _ack_count(why["prompt_tokens"]))
        return result

    def ingest(self, records: list[dict]) -> dict:
        """Submit one batch of TurnRecord.to_dict() objects; check rejected and duplicates."""
        from .collector import MAX_BATCH

        if not isinstance(records, list) or len(records) > MAX_BATCH or not all(isinstance(r, dict) for r in records):
            raise ValueError(f"expected a list of at most {MAX_BATCH} record objects")
        size = len(records)
        result = self._post("/ingest", {"records": records})
        rejected = result.get("rejected")
        _ack(isinstance(rejected, list)
             and _ack_count(result.get("accepted")) + _ack_count(result.get("duplicates")) + len(rejected) == size)
        seen = set()
        for item in rejected:
            _ack(isinstance(item, dict) and isinstance(item.get("error"), str) and bool(item["error"].strip()))
            index = _ack_count(item.get("index"))
            _ack(index < size and index not in seen)
            seen.add(index)
        return result

    def copies(self, copies: dict | list[dict]) -> dict:
        """Queue a gateway copy or list of copies. A 202 reports intake, not ledger commits."""
        if not isinstance(copies, dict) and not (isinstance(copies, list) and all(isinstance(c, dict) for c in copies)):
            raise ValueError("expected a copy object or a list of copy objects")
        size = len(copies) if isinstance(copies, list) else 1
        result = self._post("/copies", copies, expected_status=202)
        _ack(sum(_ack_count(result.get(key)) for key in ("queued", "dropped", "rejected")) == size)
        return result

    def set_scenario(self, name: str) -> dict:
        """Under prefixwise check only, set the default session for subsequent requests."""
        if not isinstance(name, str) or not name.strip() or len(name) > 200:
            raise ValueError("expected a nonblank scenario name of at most 200 characters")
        result = self._post("/check/scenario", {"name": name})
        _ack(result.get("ok") is True and result.get("scenario") == name.strip())
        return result

    def discover(self) -> dict:
        """List names registered by the server operator; does not read trace contents."""
        return self._request("/apps")

    def observe(self, app: str) -> dict:
        """Read one registered export's measurements, as in observe --json."""
        from . import registry

        registry._check_app(app, "app")
        return self._request(f"/apps/{app}/observe")

    def diagnose(self, app: str) -> dict:
        """Diagnose one registered export, as in diagnose --app NAME --json."""
        from . import registry

        registry._check_app(app, "app")
        return self._request(f"/apps/{app}/diagnose")

    def diagnose_trace(self, trace: str | bytes) -> dict:
        """Diagnose one export you hold (OTLP JSON or JSONL), as in diagnose FILE --json. The server reads it in
        memory and keeps nothing; no path is sent."""
        if isinstance(trace, bytes):
            try:
                trace = trace.decode("utf-8")
            except UnicodeDecodeError:
                raise ValueError("expected UTF-8 trace text") from None
        if not isinstance(trace, str):
            raise ValueError("expected the trace as text or bytes")
        return self._post("/diagnose", {"trace": trace})
