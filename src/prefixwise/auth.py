"""Who may call a Prefixwise server, and what for (docs/API.md, "Auth").

A request names its caller with a credential; an authenticator turns that into a Principal (who, which scopes, which
org if any); the route the request is for needs one scope. Every server (`serve`, `collect`) checks this in its front
request handler, once per request, before the body is read.

The interface a plugin is written against (`__all__`):

    SCOPES                 proxy, ingest, read, admin (admin implies all)
    Principal              who is calling: key id, scopes, org, how they proved it
    AuthRequest            what an authenticator sees of a request: method, path, headers, transport, peer cert
    AuthError              a refusal: 401, 403, 429 or 503 with a stable code
    Authenticator          authenticate(request) -> Principal | None, and optionally audit(event)
    AuditEvent             what an authenticator's audit() gets after each response (no query, body or credential)
    ENTRY_POINT_GROUP      `prefixwise.auth`: where --auth-plugin NAME is looked up
    ROUTES / route_for     every route, the one scope it needs, and how a key bound to an org is held to it there
    Headers                a request's headers, case-insensitive (what AuthRequest.headers is)
    presented_token        the token a request presents: X-Prefixwise-Token, else Bearer where Prefixwise reads it
    new_token              a new token: pwk_ + 32 random bytes in base64url
    token_sha256           the SHA-256 hex digest a token is stored and looked up by

A plugin is how you plug in your own authenticator, for example one that checks your identity provider's tokens: a
callable that takes no arguments, reads its own settings from the environment and returns an Authenticator.

The rest is the server's: Chain (the authenticators in order: plugins, the key file, the legacy token), LegacyToken,
load_plugin. The key file is prefixwise.keyfile.

Credentials: `X-Prefixwise-Token` on every route; `Authorization: Bearer` only on the routes Prefixwise answers
itself. On a route forwarded to a provider, `Authorization` is the provider's: an authenticator never sees it
there, and it is forwarded untouched. A token is never printed, logged or stored, only its SHA-256.
Standard library only.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import queue
import re
import secrets
import sys
import threading
import time
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol
from urllib.parse import parse_qs

from .records import owner_label

if TYPE_CHECKING:
    from .keyfile import KeyFile

__all__ = ["SCOPES", "Principal", "AuthRequest", "AuthError", "Authenticator", "AuditEvent", "ENTRY_POINT_GROUP",
           "ROUTES", "route_for", "Headers", "presented_token", "new_token", "token_sha256"]

SCOPES = frozenset({"proxy", "ingest", "read", "admin"})  # admin implies all
ENTRY_POINT_GROUP = "prefixwise.auth"
TOKEN_HEADER = "x-prefixwise-token"
TOKEN_PREFIX = "pwk_"
# Audit events waiting for the audit thread; past that they are dropped, counted, and told to the hooks.
AUDIT_QUEUE = int(os.environ.get("PREFIXWISE_AUTH_AUDIT_QUEUE", "10000"))
AUDIT_PATH_CHARS = 256  # an audit event's path when its route has no template: cut to this


# -- the seam ------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Principal:
    key_id: str                 # "legacy", a key-file id, a JWT sub, ...
    scopes: frozenset[str]
    org: str | None = None      # set => bound to this org (see "Org binding")
    via: str = "token"          # token | bearer | mtls | unix | open | <plugin name>
    subject: str | None = None  # human-readable: key name, cert subject, user email

    def allows(self, scope: str) -> bool:
        return scope in self.scopes or "admin" in self.scopes


@dataclass(frozen=True)
class AuthRequest:
    method: str
    path: str                   # without the query string
    headers: Mapping[str, str]  # case-insensitive
    transport: str              # tcp | tls | unix
    peer_cert: dict | None      # ssl getpeercert() under mTLS
    remote_addr: str | None


class AuthError(Exception):
    """A refusal. status is 401, 403, 429 or 503 (an authenticator that cannot check a credential now, say its store
    is stale, fails closed); code is stable (docs/API.md lists the server's); message is for people. retry_after, in
    seconds, is sent as Retry-After. principal: who was refused, when known (a key without the scope, a revoked key):
    their audit event names them."""

    def __init__(self, status: int, code: str, message: str, retry_after: float | None = None, *,
                 principal: Principal | None = None):
        if status not in (401, 403, 429, 503):
            raise ValueError(f"an AuthError is a 401, 403, 429 or 503, not {status}")
        super().__init__(message)
        self.status, self.code, self.message, self.retry_after = status, code, message, retry_after
        self.principal = principal


@dataclass(frozen=True)
class AuditEvent:
    time: float
    key_id: str | None
    org: str | None
    via: str | None
    method: str
    path: str
    status: int
    remote_addr: str | None
    # Set only on the event that reports a gap: how many events were dropped before it (the hooks fell behind).
    # That event has method "", path "" and status 0.
    dropped: int = 0


class Authenticator(Protocol):
    """authenticate: a Principal for a credential it recognises and accepts; None for no credential it recognises
    (the next authenticator is tried); raises AuthError for one it recognises but refuses (expired, revoked, rate
    limited). Any other exception is a 401 `auth_error` for that request, counted in /metrics.

    Optional: `audit(self, event: AuditEvent) -> None`, called after each response is written, off the request
    path. What it raises is counted (/metrics: prefixwise_auth_audit_errors_total) and otherwise ignored. (Not a
    member of this Protocol, so an authenticator without one still is one.)"""

    def authenticate(self, request: AuthRequest) -> Principal | None: ...


def org_mismatch(org: str, detail: str) -> AuthError:
    """403 org_mismatch: a key bound to `org` reached past it."""
    return AuthError(403, "org_mismatch", f"this key is bound to org {org!r}; {detail}")


# -- headers and credentials ---------------------------------------------------------------------------------------

class Headers(Mapping):
    """A request's headers, keys case-insensitive (stored lower-cased). The last value of a repeated header wins
    (the server refuses a request that repeats X-Prefixwise-Token or X-Prefixwise-Org)."""

    __slots__ = ("_d",)

    def __init__(self, items: Iterable[tuple[str, str]] = (), drop: tuple[str, ...] = ()):
        self._d = {k.lower(): v for k, v in items}
        for name in drop:
            self._d.pop(name, None)

    def __getitem__(self, key: str) -> str:
        return self._d[key.lower()]

    def get(self, key: str, default=None):
        return self._d.get(key.lower(), default)

    def __contains__(self, key) -> bool:
        return isinstance(key, str) and key.lower() in self._d

    def __iter__(self) -> Iterator[str]:
        return iter(self._d)

    def __len__(self) -> int:
        return len(self._d)


def presented_token(request: AuthRequest) -> tuple[str, str] | None:
    """(token, via) from X-Prefixwise-Token, else from Authorization: Bearer (present only on Prefixwise's own
    routes); None when neither carries one."""
    token = request.headers.get(TOKEN_HEADER)
    if token:
        return token, "token"
    value = request.headers.get("authorization") or ""
    if value[:7].lower() == "bearer " and value[7:].strip():
        return value[7:].strip(), "bearer"
    return None


def token_sha256(token: str) -> str:
    """The SHA-256 hex digest a key is stored and looked up by."""
    return hashlib.sha256(token.encode("utf-8", "surrogatepass")).hexdigest()


def new_token() -> str:
    """A new token: pwk_ + 32 random bytes in base64url, unpadded, so secret scanners can match the prefix."""
    return TOKEN_PREFIX + base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode()


# -- routes and scopes ---------------------------------------------------------------------------------------------

API = "/api/v1"

# Every route, the one scope it needs (None: open) and how a key bound to an org is held to it there, as docs/API.md
# lists them (tests/test_auth.py holds the two together). The first row that matches a request is its route. In a
# path, {id} is one path segment, a trailing /* is that path and anything under it, and * alone is any path; a
# method of * is any method. A request's path is matched as normal_path() gives it.
# Org rules: filter (reads cut to the org; an org= naming another is 403 org_mismatch), bind (rows with no org get
# the key's; a request naming another org is refused whole), refuse (the answer covers every org: 403
# org_mismatch), none (nothing of any org's is answered), inference (only model calls and GET /v1/models are
# forwarded, with X-Prefixwise-Org set from the key; anything else is 403 route_not_allowed).
ROUTES: tuple[tuple[str, str, str | None, str], ...] = (
    ("GET", "/health", None, "none"),
    ("HEAD", "/health", None, "none"),
    ("GET", "/metrics", "read", "refuse"),
    ("GET", "/engine", "read", "refuse"),
    ("GET", "/ledger", "read", "refuse"),
    ("GET", "/requests/{id}", "read", "filter"),
    ("GET", API, "read", "none"),
    ("GET", API + "/metrics", "read", "none"),
    ("GET", API + "/prices", "read", "none"),
    ("GET", API + "/summary", "read", "filter"),
    ("GET", API + "/breakdown", "read", "filter"),
    ("GET", API + "/timeseries", "read", "filter"),
    ("GET", API + "/requests", "read", "filter"),
    ("GET", API + "/requests/{id}", "read", "filter"),
    ("GET", API + "/sessions/{id}/turns", "read", "filter"),
    ("GET", API + "/fixes", "read", "refuse"),
    ("GET", API + "/findings", "read", "refuse"),
    ("GET", API + "/apps", "read", "refuse"),
    ("GET", API + "/apps/{id}/observe", "read", "refuse"),
    ("GET", API + "/apps/{id}/diagnose", "read", "refuse"),
    ("GET", API + "/*", "read", "refuse"),
    ("POST", API + "/explain", "read", "none"),
    ("POST", API + "/diagnose", "read", "none"),  # the caller's own trace: nothing of any org's is answered
    ("POST", API + "/ingest", "ingest", "bind"),
    ("POST", API + "/copies", "ingest", "bind"),
    ("POST", API + "/tasks", "ingest", "refuse"),
    ("POST", "/tasks", "ingest", "refuse"),
    ("POST", API + "/*", "admin", "refuse"),  # check/scenario among them: it renames the session of later requests
    ("*", "*", "proxy", "inference"),  # model traffic and anything else forwarded to the provider
)


@dataclass(frozen=True)
class Route:
    """One row of ROUTES: the scope it needs (None: open), its org rule, and its path as written there."""
    scope: str | None
    org: str
    template: str

    @property
    def own(self) -> bool:
        """Answered by Prefixwise itself (so Authorization: Bearer is a Prefixwise credential here)."""
        return self.scope != "proxy"


def _row_pattern(method: str, path: str) -> str:
    """A row as a regular expression over "METHOD path"."""
    m = "[A-Z]+" if method == "*" else re.escape(method)
    if path == "*":
        p = "/.*"
    else:
        tail = path.endswith("/*")
        p = re.escape(path[:-2] if tail else path).replace(re.escape("{id}"), "[^/]+")
        p += "(?:/.*)?" if tail else ""
    return f"{m} {p}"


_ROUTE_ROWS = tuple(Route(scope, org, path) for _, path, scope, org in ROUTES)
_ROUTE_RE = re.compile("|".join(f"(?P<r{i}>{_row_pattern(m, p)})" for i, (m, p, _, _) in enumerate(ROUTES)),
                       re.DOTALL)


def normal_path(path: str) -> str:
    """A request's path as the server routes it, for its auth check and its dispatch alike: runs of slashes made
    one, and a trailing slash dropped (`//metrics/` is `/metrics`)."""
    if "//" in path:
        path = re.sub("/{2,}", "/", path)
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/") or "/"
    return path


def route_for(method: str, path: str) -> Route:
    """The first row of ROUTES that matches a request's method and path (the query string removed; normal_path
    applied, as the server applies it before dispatching)."""
    found = _ROUTE_RE.fullmatch(f"{method} {normal_path(path)}")
    if found is None:  # (only a path that is not one: no leading slash)
        return _ROUTE_ROWS[-1]
    return _ROUTE_ROWS[int(found.lastgroup[1:])]


def check_org(principal: Principal, route: Route, query: str = "") -> None:
    """Raise 403 org_mismatch when an org-bound principal reaches past its org on this route: a route that answers
    for every org, or an `org=` in the query naming another."""
    if principal.org is None:
        return
    if route.org == "refuse":
        raise org_mismatch(principal.org, "this route answers for every org")
    if route.org == "filter" and "org=" in query:
        named = parse_qs(query, keep_blank_values=True).get("org")
        if named and named[-1] != principal.org:
            raise org_mismatch(principal.org, f"not {named[-1]!r}")


# -- the legacy token ----------------------------------------------------------------------------------------------

class LegacyToken:
    """PREFIXWISE_AUTH_TOKEN: one key, id `legacy`, with every scope. Kept as its SHA-256."""

    def __init__(self, token: str):
        self._digest = token_sha256(token)

    def authenticate(self, request: AuthRequest) -> Principal | None:
        presented = presented_token(request)
        if presented is None or not hmac.compare_digest(token_sha256(presented[0]), self._digest):
            return None
        return Principal("legacy", SCOPES, via=presented[1])


# -- the chain -----------------------------------------------------------------------------------------------------

OPEN = Principal("open", SCOPES, via="open")
UNIX = Principal("unix", SCOPES, via="unix")


class OrgNotALabel(ValueError):
    """An authenticator bound a caller to an org that is not a plain label (records.owner_label)."""


@dataclass
class Chain:
    """The authenticators in order: plugins, then the key file, then the legacy token. The first Principal wins.
    With none configured, every caller is `open` (or `unix` on a Unix socket) with every scope."""

    plugins: list = field(default_factory=list)
    keys: KeyFile | None = None
    legacy: LegacyToken | None = None

    def __post_init__(self):
        # audit_errors: audit hooks that raised; audit_dropped: events dropped (the hooks fell behind);
        # auth_errors: authenticators that raised something other than AuthError (the request got a 401)
        self.stats = {"audit_errors": 0, "audit_dropped": 0, "auth_errors": 0}
        self._stats_lock = threading.Lock()
        self._pending_drops = 0  # dropped since the hooks were last told
        self._said: set = set()  # authenticator failures already logged, by (authenticator, exception) type
        self._queue: queue.Queue | None = None
        self._auditors: tuple = ()
        self._rebuild()

    def _rebuild(self) -> None:
        self.authenticators = tuple([*self.plugins, *([self.keys] if self.keys else []),
                                     *([self.legacy] if self.legacy else [])])
        self._auditors = tuple(a for a in self.authenticators if callable(getattr(a, "audit", None)))
        if self._auditors and self._queue is None:
            self._queue = queue.Queue(max(1, AUDIT_QUEUE))
            threading.Thread(target=self._audit_loop, name="prefixwise-audit", daemon=True).start()

    def set_legacy(self, token: str | None) -> None:
        self.legacy = LegacyToken(token) if token else None
        self._rebuild()

    @property
    def configured(self) -> bool:
        return bool(self.authenticators)

    @property
    def audited(self) -> bool:
        return bool(self._auditors)

    def _count(self, name: str, n: int = 1) -> None:
        with self._stats_lock:
            self.stats[name] += n

    def authenticate(self, request: AuthRequest) -> Principal:
        """The caller, or AuthError (401 when no authenticator recognises a credential, or one fails)."""
        for authenticator in self.authenticators:
            try:
                principal = authenticator.authenticate(request)
                if principal is not None and principal.org is not None and owner_label(principal.org) is None:
                    raise OrgNotALabel  # rows keep only a label (records.LABEL): its proxied rows would lose the org
            except AuthError:
                raise
            except Exception as exc:  # noqa: BLE001 - a broken authenticator refuses the request; serving goes on
                self._count("auth_errors")
                kind = (type(authenticator).__name__, type(exc).__name__)
                if kind not in self._said:  # said once per kind; the exception's text may hold a credential
                    self._said.add(kind)
                    print(f"prefixwise: authenticator {kind[0]} raised {kind[1]}: its requests get 401 auth_error "
                          "(counted in prefixwise_auth_errors_total)", file=sys.stderr, flush=True)
                raise AuthError(401, "auth_error", "the request could not be authenticated") from None
            if principal is not None:
                return principal
        if not self.authenticators:
            return UNIX if request.transport == "unix" else OPEN
        raise AuthError(401, "unauthenticated", "missing or wrong X-Prefixwise-Token (or Authorization: Bearer on "
                                                "Prefixwise's own routes)")

    def authorize(self, request: AuthRequest, route: Route, query: str = "") -> Principal:
        """authenticate, then the route's scope and org rule (query: the request's query string). Raises
        AuthError, with the principal on it when the caller was known."""
        principal = self.authenticate(request)
        try:
            if not principal.allows(route.scope):
                raise AuthError(403, "insufficient_scope", f"this key does not have the {route.scope} scope")
            check_org(principal, route, query)
        except AuthError as exc:
            exc.principal = principal
            raise
        return principal

    def audit(self, event: AuditEvent) -> None:
        """Hand the event to every authenticator's audit(), on the audit thread. Never blocks: past AUDIT_QUEUE
        waiting, an event is dropped, counted, and the hooks are told how many with the next one."""
        if self._queue is None:
            return
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            with self._stats_lock:
                self.stats["audit_dropped"] += 1
                self._pending_drops += 1

    def _audit_loop(self) -> None:
        while True:
            try:
                event = self._queue.get(timeout=1.0)
            except queue.Empty:
                event = None
            if event is not None:
                self._deliver(event)
            with self._stats_lock:
                dropped, self._pending_drops = self._pending_drops, 0
            if dropped:
                self._deliver(AuditEvent(time.time(), None, None, None, "", "", 0, None, dropped=dropped))

    def _deliver(self, event: AuditEvent) -> None:
        for auditor in self._auditors:
            try:
                auditor.audit(event)
            except Exception:  # noqa: BLE001 - an audit hook never breaks serving; it is counted
                self._count("audit_errors")

    def reload(self) -> None:
        if self.keys is not None:
            self.keys.reload()

    def close(self) -> None:
        if self.keys is not None:
            self.keys.close()


# -- plugins -------------------------------------------------------------------------------------------------------

class PluginError(ValueError):
    pass


def load_plugin(name: str):
    """--auth-plugin NAME: an entry point in group prefixwise.auth, or module:callable. The callable takes no
    arguments and returns an Authenticator. Raises PluginError saying what went wrong."""
    import importlib

    try:
        if ":" in name:
            module, _, attr = name.partition(":")
            factory = importlib.import_module(module)
            for part in attr.split("."):
                factory = getattr(factory, part)
        else:
            from importlib.metadata import entry_points

            found = [ep for ep in entry_points(group=ENTRY_POINT_GROUP) if ep.name == name]
            if not found:
                known = sorted(ep.name for ep in entry_points(group=ENTRY_POINT_GROUP))
                raise PluginError(f"no entry point {name!r} in group {ENTRY_POINT_GROUP} (installed: "
                                  f"{', '.join(known) or 'none'}); or pass module:callable")
            factory = found[0].load()
        authenticator = factory()
    except PluginError:
        raise
    except Exception as exc:  # noqa: BLE001 - whatever the plugin raises, the server says so and stops
        raise PluginError(f"{type(exc).__name__}: {exc}") from exc
    if not callable(getattr(authenticator, "authenticate", None)):
        raise PluginError(f"it returned {type(authenticator).__name__}, which has no authenticate(request)")
    return authenticator
