"""Who may call a Prefixwise server, and what for (docs/API.md, "Auth").

A request names its caller with a credential; an authenticator turns that into a Principal (who, which scopes, which
org if any); the route the request is for needs one scope. Every server (`serve`, `collect`) checks this in its front
request handler, once per request, before the body is read.

    SCOPES                 proxy, ingest, read, admin (admin implies all)
    Principal              who is calling: key id, scopes, org, how they proved it
    AuthRequest            what an authenticator sees of a request: method, path, headers, transport, peer cert
    AuthError              a refusal: 401, 403 or 429 with a stable code
    Authenticator          authenticate(request) -> Principal | None, and optionally audit(event)
    AuditEvent             what an authenticator's audit() gets after each response (no query, body or credential)
    ROUTES / route_for     the scope (and the org rule) of every route
    KeyFile                the key file: scoped keys stored as SHA-256 digests, reloaded on change and on SIGHUP
    LegacyToken            PREFIXWISE_AUTH_TOKEN as one key, id `legacy`, with every scope
    Chain                  the authenticators in order: plugins, the key file, the legacy token
    load_plugin            --auth-plugin NAME: an entry point in group `prefixwise.auth`, or module:callable

A plugin is how you plug in your own authenticator, for example one that checks your identity provider's tokens: a
callable that takes no arguments, reads its own settings from the environment and returns an Authenticator.

Credentials: `X-Prefixwise-Token` on every route; `Authorization: Bearer` only on the routes Prefixwise answers
itself. On a route forwarded to a provider, `Authorization` is the provider's: an authenticator never sees it
there, and it is forwarded untouched.

A token is never printed, logged or stored: the key file holds its SHA-256, and lookups are by that digest.
Standard library only.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import queue
import re
import secrets
import stat
import sys
import tempfile
import threading
import time
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol
from urllib.parse import parse_qs

SCOPES = frozenset({"proxy", "ingest", "read", "admin"})  # admin implies all
TOKEN_PREFIX = "pwk_"  # a key-file token: pwk_ + 32 random bytes in base64url, so secret scanners can match it
TOKEN_HEADER = "x-prefixwise-token"
ORG_HEADER = "x-prefixwise-org"
RELOAD_SECONDS = 1.0  # how often the key file's mtime is checked
AUDIT_QUEUE = 10_000  # audit events waiting for the audit thread; past that they are dropped and counted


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
    """A refusal. status is 401, 403 or 429; code is stable (docs/API.md lists them); message is for people."""

    def __init__(self, status: int, code: str, message: str, retry_after: float | None = None):
        if status not in (401, 403, 429):
            raise ValueError(f"an AuthError is a 401, 403 or 429, not {status}")
        super().__init__(message)
        self.status, self.code, self.message, self.retry_after = status, code, message, retry_after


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


class Authenticator(Protocol):
    """authenticate: a Principal for a credential it recognises and accepts; None for no credential it recognises
    (the next authenticator is tried); raises AuthError for one it recognises but refuses (expired, revoked, rate
    limited).

    Optional: `audit(self, event: AuditEvent) -> None`, called after each response is written, off the request
    path. What it raises is counted (/metrics: prefixwise_auth_audit_errors_total) and otherwise ignored."""

    def authenticate(self, request: AuthRequest) -> Principal | None: ...


# -- headers and credentials ---------------------------------------------------------------------------------------

class Headers(Mapping):
    """A request's headers, keys case-insensitive (stored lower-cased). The last value of a repeated header wins."""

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
    """A new key-file token: pwk_ + 32 random bytes in base64url, unpadded."""
    return TOKEN_PREFIX + base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode()


# -- routes and scopes ---------------------------------------------------------------------------------------------

API = "/api/v1"


@dataclass(frozen=True)
class Route:
    """The scope a route needs (None: open) and how a key bound to an org is held to it there:
    filter: reads cut to the org (an org= naming another is 403 org_mismatch);
    bind: rows with no org get the key's, a request naming another org is refused whole (403 org_mismatch);
    header: X-Prefixwise-Org is set from the key, over the client's;
    none: nothing of any org's is answered;
    refuse: the answer covers every org, so an org-bound key gets 403 org_mismatch."""
    scope: str | None
    org: str = "refuse"

    @property
    def own(self) -> bool:
        """Answered by Prefixwise itself (so Authorization: Bearer is a Prefixwise credential here)."""
        return self.scope != "proxy"


# Every route and the one scope it needs, as docs/API.md lists them (tests/test_auth.py holds the two together).
# (method, path, scope, org rule). {id} is one path segment or more; `*` is any other path.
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
    ("GET", API + "/*", "read", "refuse"),
    ("POST", API + "/explain", "read", "none"),
    ("POST", API + "/check/scenario", "read", "none"),
    ("POST", API + "/ingest", "ingest", "bind"),
    ("POST", API + "/copies", "ingest", "bind"),
    ("POST", API + "/tasks", "ingest", "refuse"),
    ("POST", "/tasks", "ingest", "refuse"),
    ("POST", API + "/*", "admin", "refuse"),
    ("*", "*", "proxy", "header"),  # model traffic and anything else forwarded to the provider
)

_EXACT = {(m, p): Route(s, o) for m, p, s, o in ROUTES if "{" not in p and "*" not in p}
_API_GET_DEFAULT = Route("read", "refuse")
_API_POST_DEFAULT = Route("admin", "refuse")
_READ_FILTER = Route("read", "filter")
_PROXY = Route("proxy", "header")
_TURNS = re.compile(re.escape(API) + r"/sessions/.+/turns")


def route_for(method: str, path: str) -> Route:
    """The Route of a request, by its method and path (the query string removed, aliases mapped)."""
    found = _EXACT.get((method, path))
    if found is not None:
        return found
    if path.startswith(API + "/") or path == API:
        trimmed = path.rstrip("/") or "/"
        found = _EXACT.get((method, trimmed))
        if found is not None:
            return found
        if method == "GET":
            if trimmed.startswith(API + "/requests/") or _TURNS.fullmatch(trimmed):
                return _READ_FILTER
            return _API_GET_DEFAULT
        if method == "POST":
            return _API_POST_DEFAULT
        return _PROXY  # HEAD, DELETE: forwarded, as any other path
    if method == "GET" and path.startswith("/requests/"):
        return _READ_FILTER
    return _PROXY


def check_org(principal: Principal, route: Route, query: str = "") -> None:
    """Raise 403 org_mismatch when an org-bound principal reaches past its org on this route: a route that answers
    for every org, or an `org=` in the query naming another."""
    if principal.org is None:
        return
    if route.org == "refuse":
        raise AuthError(403, "org_mismatch", f"this key is bound to org {principal.org!r}; this route answers "
                                             "for every org")
    if route.org == "filter" and "org=" in query:
        named = parse_qs(query, keep_blank_values=True).get("org")
        if named and named[-1] != principal.org:
            raise AuthError(403, "org_mismatch", f"this key is bound to org {principal.org!r}, not {named[-1]!r}")


# -- the key file --------------------------------------------------------------------------------------------------

class KeyFileError(ValueError):
    pass


@dataclass(frozen=True)
class Key:
    id: str
    name: str
    sha256: str
    scopes: frozenset[str]
    expires: float | None = None   # unix seconds
    disabled: bool = False
    cert_subject: str | None = None


_HEX64 = re.compile(r"[0-9a-f]{64}")
_FIELDS = {"id", "name", "sha256", "scopes", "expires", "disabled", "cert_subject"}


def parse_time(value: str) -> float:
    """ISO 8601 (Z or an offset; no zone is UTC) as unix seconds. Raises ValueError."""
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


def format_time(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_keys(data: bytes | str) -> list[Key]:
    """The keys in a key file's text. Raises KeyFileError naming what is wrong, never a digest or a token."""
    try:
        doc = json.loads(data)
    except ValueError as exc:
        raise KeyFileError(f"not JSON ({exc})") from None
    raw = doc.get("keys") if isinstance(doc, dict) else None
    if not isinstance(raw, list):
        raise KeyFileError('expected {"keys": [...]}')
    keys, ids, subjects = [], set(), set()
    for i, entry in enumerate(raw):
        where = f"keys[{i}]"
        if not isinstance(entry, dict):
            raise KeyFileError(f"{where} is not an object")
        if "org" in entry:
            raise KeyFileError(f"{where} has an org: the key file has no org field (a key here is not bound to one)")
        unknown = set(entry) - _FIELDS
        if unknown:
            raise KeyFileError(f"{where} has unknown fields {sorted(unknown)}")
        kid, digest, scopes = entry.get("id"), entry.get("sha256"), entry.get("scopes")
        if not isinstance(kid, str) or not kid:
            raise KeyFileError(f"{where}.id must be a non-empty string")
        if kid in ids:
            raise KeyFileError(f"{where}.id {kid!r} is repeated")
        ids.add(kid)
        if not isinstance(digest, str) or not _HEX64.fullmatch(digest):
            raise KeyFileError(f"{where}.sha256 must be 64 lower-case hex digits")
        if not isinstance(scopes, list) or not scopes or not all(isinstance(s, str) for s in scopes):
            raise KeyFileError(f"{where}.scopes must be a non-empty list")
        bad = set(scopes) - SCOPES
        if bad:
            raise KeyFileError(f"{where}.scopes: unknown {sorted(bad)}; scopes: {sorted(SCOPES)}")
        expires = entry.get("expires")
        if expires is not None:
            try:
                expires = parse_time(expires) if isinstance(expires, str) else None
            except ValueError:
                expires = None
            if expires is None:
                raise KeyFileError(f"{where}.expires must be an ISO 8601 time or null")
        disabled = entry.get("disabled", False)
        if not isinstance(disabled, bool):
            raise KeyFileError(f"{where}.disabled must be true or false")
        subject = entry.get("cert_subject")
        if subject is not None and (not isinstance(subject, str) or not subject):
            raise KeyFileError(f"{where}.cert_subject must be a non-empty string or null")
        if subject is not None and subject in subjects:
            raise KeyFileError(f"{where}.cert_subject {subject!r} is another key's too")
        subjects.add(subject)
        name = entry.get("name", "")
        if not isinstance(name, str):
            raise KeyFileError(f"{where}.name must be a string")
        keys.append(Key(kid, name, digest, frozenset(scopes), expires, disabled, subject))
    return keys


_RFC4514 = {"commonName": "CN", "organizationName": "O", "organizationalUnitName": "OU", "countryName": "C",
            "localityName": "L", "stateOrProvinceName": "ST", "streetAddress": "STREET", "domainComponent": "DC",
            "userId": "UID"}


def _escape_dn(value: str) -> str:
    out = re.sub(r'([,+"\\<>;])', r"\\\1", value)
    if out[:1] in ("#", " "):
        out = "\\" + out
    if out.endswith(" ") and not out.endswith("\\ "):
        out = out[:-1] + "\\ "
    return out


def cert_subjects(peer_cert: dict | None) -> tuple[str, ...]:
    """The names a client certificate is known by in a key's cert_subject: its CN, and its whole subject as an
    RFC 4514 string (most specific part first: CN=client,O=Example,C=GB)."""
    if not peer_cert:
        return ()
    rdns = peer_cert.get("subject") or ()
    names = []
    for rdn in rdns:
        names.append("+".join(f"{_RFC4514.get(k, k)}={_escape_dn(v)}" for k, v in rdn))
    cns = [v for rdn in rdns for k, v in rdn if k == "commonName"]
    full = ",".join(reversed(names))
    return tuple(dict.fromkeys([*cns[-1:], full]))  # the last CN is the most specific one


class KeyFile:
    """--keys-file PATH: an Authenticator over the keys in a JSON file, looked up by the SHA-256 of the token sent.

    The file is read at start (a file that cannot be read or parsed stops the server), checked for a change of mtime
    at most once a second by a background thread, and read again on reload() (SIGHUP). A reload that fails keeps the
    keys loaded before and says so once. Nothing on the request path touches the disk."""

    def __init__(self, path: str, *, poll: float | None = RELOAD_SECONDS, log=None):
        self.path = path
        self._log = log or (lambda line: print(f"prefixwise: {line}", file=sys.stderr, flush=True))
        self._lock = threading.Lock()  # one reload at a time
        self._failing: str | None = None  # why reloads have failed since the last good one (said once)
        self.reloads = {"ok": 0, "failed": 0}
        self._signature = None
        keys, self._signature = self._read()  # raises KeyFileError at start
        self._install(keys)
        self._stop = threading.Event()
        self._thread = None
        if poll:
            self._thread = threading.Thread(target=self._watch, args=(poll,), name="prefixwise-keys", daemon=True)
            self._thread.start()

    def _read(self):
        try:
            st = os.stat(self.path)
            with open(self.path, "rb") as f:
                data = f.read()
        except OSError as exc:
            raise KeyFileError(f"cannot read {self.path}: {exc.strerror or exc}") from None
        return parse_keys(data), (st.st_mtime_ns, st.st_size, st.st_ino)

    def _install(self, keys: list[Key]) -> None:
        # One assignment: a request sees the old keys or the new ones, never a mix.
        self._by_digest = ({k.sha256: k for k in keys}, {k.cert_subject: k for k in keys if k.cert_subject})
        self.count = len(keys)

    def mode_warning(self) -> str | None:
        """A warning when the file is readable by its group or by others."""
        try:
            mode = stat.S_IMODE(os.stat(self.path).st_mode)
        except OSError:
            return None
        if mode & 0o044:
            return (f"WARNING: the keys file {self.path} is readable by group or others (mode {mode:04o}); "
                    f"chmod 600 {self.path}")
        return None

    def reload(self) -> bool:
        """Read the file again. True when the new keys are in use; on failure the old keys stay."""
        with self._lock:
            try:
                keys, signature = self._read()
            except KeyFileError as exc:
                self.reloads["failed"] += 1
                reason = str(exc)
                try:  # a failed read is not retried until the file changes again
                    st = os.stat(self.path)
                    self._signature = (st.st_mtime_ns, st.st_size, st.st_ino)
                except OSError:
                    pass
                if self._failing is None:  # said once until a reload works again
                    self._failing = reason
                    self._log(f"keys file {self.path} not reloaded: {reason}; still using the {self.count} key(s) "
                              "loaded before")
                return False
            self._install(keys)
            self._signature = signature
            self.reloads["ok"] += 1
            if self._failing is not None:
                self._failing = None
            self._log(f"keys file {self.path} reloaded: {self.count} key(s)")
            return True

    def _watch(self, every: float) -> None:
        while not self._stop.wait(every):
            try:
                st = os.stat(self.path)
                signature = (st.st_mtime_ns, st.st_size, st.st_ino)
            except OSError:
                signature = None
            if signature != self._signature:
                self.reload()

    def close(self) -> None:
        self._stop.set()

    def authenticate(self, request: AuthRequest) -> Principal | None:
        by_digest, by_subject = self._by_digest
        presented = presented_token(request)
        key, via = None, None
        if presented is not None:
            digest = token_sha256(presented[0])
            key = by_digest.get(digest)
            if key is not None and not hmac.compare_digest(digest, key.sha256):
                key = None
            via = presented[1]
        if key is None and by_subject and request.peer_cert:
            for name in cert_subjects(request.peer_cert):
                key = by_subject.get(name)
                if key is not None:
                    via = "mtls"
                    break
        if key is None:
            return None
        if key.disabled:
            raise AuthError(401, "key_disabled", f"key {key.id} is revoked")
        if key.expires is not None and key.expires <= time.time():
            raise AuthError(401, "key_expired", f"key {key.id} expired at {format_time(key.expires)}")
        return Principal(key.id, key.scopes, via=via, subject=key.name or key.cert_subject)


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


@dataclass
class Chain:
    """The authenticators in order: plugins, then the key file, then the legacy token. The first Principal wins.
    With none configured, every caller is `open` (or `unix` on a Unix socket) with every scope."""

    plugins: list = field(default_factory=list)
    keys: KeyFile | None = None
    legacy: LegacyToken | None = None

    def __post_init__(self):
        self.stats = {"audit_errors": 0, "audit_dropped": 0}
        self._queue: queue.Queue | None = None
        self._auditors: tuple = ()
        self._rebuild()

    def _rebuild(self) -> None:
        self.authenticators = tuple([*self.plugins, *([self.keys] if self.keys else []),
                                     *([self.legacy] if self.legacy else [])])
        self._auditors = tuple(a for a in self.authenticators if callable(getattr(a, "audit", None)))
        if self._auditors and self._queue is None:
            self._queue = queue.Queue(AUDIT_QUEUE)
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

    def authenticate(self, request: AuthRequest) -> Principal:
        """The caller, or AuthError (401 when no authenticator recognises a credential)."""
        for authenticator in self.authenticators:
            principal = authenticator.authenticate(request)
            if principal is not None:
                return principal
        if not self.authenticators:
            return UNIX if request.transport == "unix" else OPEN
        raise AuthError(401, "unauthenticated", "missing or wrong X-Prefixwise-Token (or Authorization: Bearer on "
                                                "Prefixwise's own routes)")

    def authorize(self, request: AuthRequest, route: Route, query: str = "") -> Principal:
        """authenticate, then the route's scope and org rule (query: the request's query string). Raises
        AuthError."""
        principal = self.authenticate(request)
        if not principal.allows(route.scope):
            raise AuthError(403, "insufficient_scope", f"this key does not have the {route.scope} scope")
        check_org(principal, route, query)
        return principal

    def audit(self, event: AuditEvent) -> None:
        """Hand the event to every authenticator's audit(), on the audit thread. Never blocks."""
        if self._queue is None:
            return
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            self.stats["audit_dropped"] += 1

    def _audit_loop(self) -> None:
        while True:
            event = self._queue.get()
            for auditor in self._auditors:
                try:
                    auditor.audit(event)
                except Exception:  # noqa: BLE001 - an audit hook never breaks serving; it is counted
                    self.stats["audit_errors"] += 1

    def reload(self) -> None:
        if self.keys is not None:
            self.keys.reload()

    def close(self) -> None:
        if self.keys is not None:
            self.keys.close()


# -- plugins -------------------------------------------------------------------------------------------------------

class PluginError(ValueError):
    pass


ENTRY_POINT_GROUP = "prefixwise.auth"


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


# -- the key file, as `prefixwise keys` edits it -------------------------------------------------------------------

def parse_expiry(value: str, now: float | None = None) -> float:
    """--expires: a duration from now (90d, 12h, 2w) or an ISO 8601 time. Raises ValueError."""
    v = value.strip().lower()
    units = {"h": 3600, "d": 86400, "w": 604800}
    if v[-1:] in units and v[:-1].isdigit():
        return (now if now is not None else time.time()) + int(v[:-1]) * units[v[-1]]
    return parse_time(value)


def _load_doc(path: str) -> dict:
    try:
        with open(path, "rb") as f:
            data = f.read()
    except FileNotFoundError:
        return {"keys": []}
    parse_keys(data)  # refuse to edit a file the server would refuse
    return json.loads(data)


def _write_doc(path: str, doc: dict) -> None:
    """Write atomically (a temporary file in the same directory, then a rename), mode 0600."""
    folder = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix=".keys-", dir=folder)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def create_key(path: str, name: str, scopes: Iterable[str], expires: float | None = None,
               cert_subject: str | None = None) -> tuple[str, dict]:
    """Add a key to the file (created if missing). Returns (the token, shown once; the entry as written)."""
    scopes = sorted(set(scopes))
    bad = set(scopes) - SCOPES
    if not scopes or bad:
        raise KeyFileError(f"scopes must be some of {sorted(SCOPES)}" + (f", not {sorted(bad)}" if bad else ""))
    doc = _load_doc(path)
    ids = {k.get("id") for k in doc["keys"]}
    kid = "key_" + secrets.token_hex(6)
    while kid in ids:
        kid = "key_" + secrets.token_hex(6)
    token = new_token()
    entry = {"id": kid, "name": name, "sha256": token_sha256(token), "scopes": scopes,
             "expires": format_time(expires) if expires is not None else None, "disabled": False,
             "cert_subject": cert_subject}
    doc["keys"].append(entry)
    _write_doc(path, doc)
    return token, entry


def list_keys(path: str) -> list[Key]:
    try:
        with open(path, "rb") as f:
            return parse_keys(f.read())
    except FileNotFoundError:
        return []


def revoke_key(path: str, key_id: str) -> bool:
    """Mark a key disabled. False when no key has that id."""
    doc = _load_doc(path)
    for entry in doc["keys"]:
        if entry.get("id") == key_id:
            entry["disabled"] = True
            _write_doc(path, doc)
            return True
    return False


def describe(key: Key, now: float | None = None) -> str:
    """active, revoked, or expired."""
    if key.disabled:
        return "revoked"
    if key.expires is not None and key.expires <= (now if now is not None else time.time()):
        return "expired"
    return "active"


__all__ = ["SCOPES", "Principal", "AuthRequest", "AuthError", "Authenticator", "AuditEvent", "Headers", "Route",
           "ROUTES", "route_for", "check_org", "KeyFile", "KeyFileError", "LegacyToken", "Chain", "load_plugin",
           "PluginError", "ENTRY_POINT_GROUP", "new_token", "token_sha256", "presented_token", "cert_subjects",
           "create_key", "list_keys", "revoke_key", "parse_expiry"]
