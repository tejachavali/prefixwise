"""The key file (--keys-file, PREFIXWISE_KEYS_FILE): scoped keys, stored as the SHA-256 of each token.

    {"keys": [{"id", "name", "sha256", "scopes": [...], "expires": ISO 8601 | null, "disabled": bool,
               "cert_cn": str | null, "cert_dn": str | null}]}

KeyFile is the authenticator the server builds from it (prefixwise.auth.Chain tries it after any plugin). A token is
`pwk_` + 32 random bytes in base64url (auth.new_token); the file never holds one. Under mTLS, a key
with a `cert_cn` is the client whose certificate's one common name is that, and a key with a `cert_dn` is the client
whose certificate's whole subject is that RFC 4514 name (compared as a set of attributes, in any order).

`prefixwise keys new|list|revoke` edit the file (create_key, list_keys, revoke_key): each edit holds an exclusive lock
on PATH.lock for the whole read, change and write, and writes a new file in place by a rename, mode 600.
Standard library only.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import stat
import sys
import tempfile
import threading
import time
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone

from .auth import SCOPES, AuthError, AuthRequest, Principal, new_token, presented_token, token_sha256

RELOAD_SECONDS = 1.0  # how often the file's mtime is checked
FIELDS = {"id", "name", "sha256", "scopes", "expires", "disabled", "cert_cn", "cert_dn"}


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
    cert_cn: str | None = None
    cert_dn: frozenset | None = None  # parse_dn()'s form
    cert_dn_text: str | None = None   # as written in the file


def format_time(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# -- certificate names ---------------------------------------------------------------------------------------------

# ssl.getpeercert() names attributes by their long names; a cert_dn may use either.
_SHORT = {"COMMONNAME": "CN", "ORGANIZATIONNAME": "O", "ORGANIZATIONALUNITNAME": "OU", "COUNTRYNAME": "C",
          "LOCALITYNAME": "L", "STATEORPROVINCENAME": "ST", "STREETADDRESS": "STREET", "DOMAINCOMPONENT": "DC",
          "USERID": "UID", "EMAILADDRESS": "EMAILADDRESS", "SERIALNUMBER": "SERIALNUMBER"}


def _attr(name: str) -> str:
    upper = name.strip().upper()
    return _SHORT.get(upper, upper)


def _split(text: str, sep: str) -> list[str]:
    """`text` cut at each `sep` that no backslash escapes (the escapes are kept, for _unescape)."""
    parts, cur, i = [], [], 0
    while i < len(text):
        c = text[i]
        if c == "\\" and i + 1 < len(text):
            cur.append(text[i:i + 2])
            i += 2
            continue
        if c == sep:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    parts.append("".join(cur))
    return parts


def _unescape(value: str) -> str:
    out, i = bytearray(), 0
    while i < len(value):
        c = value[i]
        if c == "\\":
            pair = value[i + 1:i + 3]
            if re.fullmatch(r"[0-9A-Fa-f]{2}", pair):
                out += bytes.fromhex(pair)
                i += 3
                continue
            if i + 1 >= len(value):
                raise ValueError("a name ends with a backslash")
            out += value[i + 1].encode()
            i += 2
            continue
        out += c.encode()
        i += 1
    return out.decode("utf-8")


def parse_dn(text: str) -> frozenset:
    """An RFC 4514 name (CN=svc,O=Example,C=GB) as a set of RDNs, each a set of (attribute, value): the same set
    whatever order its parts are written in. Raises ValueError."""
    rdns = []
    for rdn in _split(text, ","):
        avas = []
        for ava in _split(rdn, "+"):
            kind, sep, value = ava.partition("=")
            if not sep or not kind.strip() or not value.strip() or value.strip().startswith("#"):
                raise ValueError(f"{ava!r} is not attribute=value")
            avas.append((_attr(kind), _unescape(value.strip())))
        rdns.append(frozenset(avas))
    return frozenset(rdns)


def cert_identity(peer_cert: dict | None) -> tuple[str | None, frozenset | None]:
    """(its common name, its subject as parse_dn() gives a name) for a client certificate as ssl.getpeercert() gives
    it; (None, None) for none, and for a certificate with more than one common name, which names no one."""
    if not peer_cert:
        return None, None
    rdns = peer_cert.get("subject") or ()
    cns = [v for rdn in rdns for k, v in rdn if _attr(k) == "CN"]
    if len(cns) > 1:
        return None, None
    return (cns[0] if cns else None), frozenset(frozenset((_attr(k), v) for k, v in rdn) for rdn in rdns)


# -- reading the file ----------------------------------------------------------------------------------------------

def parse_keys(data: bytes | str) -> list[Key]:
    """The keys in a key file's text. Raises KeyFileError naming what is wrong, never a digest or a token."""
    from .gateway_import import parse_time

    try:
        doc = json.loads(data)
    except ValueError as exc:
        raise KeyFileError(f"not JSON ({exc})") from None
    raw = doc.get("keys") if isinstance(doc, dict) else None
    if not isinstance(raw, list):
        raise KeyFileError('expected {"keys": [...]}')
    keys: list[Key] = []
    seen: dict[str, set] = {"id": set(), "sha256": set(), "cert_cn": set(), "cert_dn": set()}
    for i, entry in enumerate(raw):
        where = f"keys[{i}]"
        if not isinstance(entry, dict):
            raise KeyFileError(f"{where} is not an object")
        if "org" in entry:
            raise KeyFileError(f"{where} has an org: the key file has no org field (a key here is not bound to one)")
        unknown = set(entry) - FIELDS
        if unknown:
            raise KeyFileError(f"{where} has unknown fields {sorted(unknown)}")
        kid, digest, scopes = entry.get("id"), entry.get("sha256"), entry.get("scopes")
        if not isinstance(kid, str) or not kid:
            raise KeyFileError(f"{where}.id must be a non-empty string")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise KeyFileError(f"{where}.sha256 must be 64 lower-case hex digits")
        if not isinstance(scopes, list) or not scopes or not all(isinstance(s, str) for s in scopes):
            raise KeyFileError(f"{where}.scopes must be a non-empty list")
        bad = set(scopes) - SCOPES
        if bad:
            raise KeyFileError(f"{where}.scopes: unknown {sorted(bad)}; scopes: {sorted(SCOPES)}")
        expires = entry.get("expires")
        if expires is not None:
            expires = parse_time(expires) if isinstance(expires, str) else None
            if expires is None:
                raise KeyFileError(f"{where}.expires must be an ISO 8601 time or null")
        disabled = entry.get("disabled", False)
        if not isinstance(disabled, bool):
            raise KeyFileError(f"{where}.disabled must be true or false")
        name = entry.get("name", "")
        if not isinstance(name, str):
            raise KeyFileError(f"{where}.name must be a string")
        cn, dn_text = entry.get("cert_cn"), entry.get("cert_dn")
        if cn is not None and (not isinstance(cn, str) or not cn or "=" in cn or "," in cn):
            raise KeyFileError(f"{where}.cert_cn cannot hold '=' or ',' (a common name; a whole subject goes in "
                               "cert_dn)" if isinstance(cn, str) and cn else f"{where}.cert_cn must be a string")
        dn = None
        if dn_text is not None:
            try:
                dn = parse_dn(dn_text) if isinstance(dn_text, str) else None
            except ValueError:
                dn = None
            if not dn:
                raise KeyFileError(f"{where}.cert_dn is not an RFC 4514 name such as CN=router,O=Example")
        for what, value in (("id", kid), ("sha256", digest), ("cert_cn", cn), ("cert_dn", dn)):
            if value is not None and value in seen[what]:
                raise KeyFileError(f"{where}.{what} is another key's" if what != "id"
                                   else f"{where}.id {kid!r} is repeated")
            seen[what].add(value)
        keys.append(Key(kid, name, digest, frozenset(scopes), expires, disabled, cn, dn, dn_text))
    return keys


class KeyFile:
    """--keys-file PATH: an Authenticator over the keys in a JSON file, looked up by the SHA-256 of the token sent.

    The file is read at start (a file that cannot be read or parsed stops the server), checked for a change of mtime
    once a second by a background thread (poll_once), and read again on reload() (SIGHUP). A reload that fails keeps
    the keys loaded before and says so once, until one works. Nothing on the request path touches the disk."""

    def __init__(self, path: str, *, poll: float | None = RELOAD_SECONDS, log=None):
        self.path = path
        self._log = log or (lambda line: print(f"prefixwise: {line}", file=sys.stderr, flush=True))
        self._lock = threading.Lock()  # one reload at a time
        self._failing = False  # reloads have failed since the last that worked (said once)
        data, self._signature = self._read()  # raises KeyFileError at start
        self._install(parse_keys(data))
        self._stop = threading.Event()
        if poll:
            threading.Thread(target=self._watch, args=(poll,), name="prefixwise-keys", daemon=True).start()

    def _read(self) -> tuple[bytes, tuple]:
        """The file's bytes, and the signature (mtime, size, inode) of the very file read, taken before reading it:
        a writer that changes it after this read changes the signature too."""
        try:
            with open(self.path, "rb") as f:
                st = os.fstat(f.fileno())
                return f.read(), (st.st_mtime_ns, st.st_size, st.st_ino)
        except OSError as exc:
            raise KeyFileError(f"cannot read {self.path}: {exc.strerror or exc}") from None

    def _install(self, keys: list[Key]) -> None:
        # One assignment: a request sees the old keys or the new ones, never a mix.
        self._index = ({k.sha256: k for k in keys}, {k.cert_cn: k for k in keys if k.cert_cn},
                       {k.cert_dn: k for k in keys if k.cert_dn})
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
                data, signature = self._read()
            except KeyFileError as exc:
                self._signature = None  # gone or unreadable: read again once it is back
                return self._failed(str(exc))
            self._signature = signature  # (a file that does not parse is read again only once it changes)
            try:
                keys = parse_keys(data)
            except KeyFileError as exc:
                return self._failed(str(exc))
            self._install(keys)
            self._failing = False
            self._log(f"keys file {self.path} reloaded: {self.count} key(s)")
            return True

    def _failed(self, reason: str) -> bool:
        if not self._failing:
            self._failing = True
            self._log(f"keys file {self.path} not reloaded: {reason}; still using the {self.count} key(s) loaded "
                      "before")
        return False

    def poll_once(self) -> None:
        """Read the file again if it changed since it was last read (what the watcher does each second)."""
        try:
            st = os.stat(self.path)
            signature = (st.st_mtime_ns, st.st_size, st.st_ino)
        except OSError:
            signature = None
        if signature != self._signature:
            self.reload()

    def _watch(self, every: float) -> None:
        while not self._stop.wait(every):
            self.poll_once()

    def close(self) -> None:
        self._stop.set()

    def authenticate(self, request: AuthRequest) -> Principal | None:
        by_digest, by_cn, by_dn = self._index
        presented = presented_token(request)
        if presented is not None:
            # A token that is no key's is no one, whatever certificate came with it.
            digest = token_sha256(presented[0])
            key = by_digest.get(digest)
            # The lookup found it by the digest; the constant-time compare keeps the match itself free of any timing
            # that depends on the digest, should the lookup ever become one that compares as it goes.
            if key is None or not hmac.compare_digest(digest, key.sha256):
                return None
            via = presented[1]
        else:
            cn, dn = cert_identity(request.peer_cert)
            key = by_cn.get(cn) if cn is not None else None
            if key is None and dn is not None:
                key = by_dn.get(dn)
            if key is None:
                return None
            via = "mtls"
        principal = Principal(key.id, key.scopes, via=via, subject=key.name or key.cert_cn or key.cert_dn_text)
        if key.disabled:
            raise AuthError(401, "key_disabled", f"key {key.id} is revoked", principal=principal)
        if key.expires is not None and key.expires <= time.time():
            raise AuthError(401, "key_expired", f"key {key.id} expired at {format_time(key.expires)}",
                            principal=principal)
        return principal


# -- editing the file (prefixwise keys) ----------------------------------------------------------------------------

@contextmanager
def _locked(path: str):
    """An exclusive lock on PATH.lock for one whole edit, so concurrent edits never lose one another. (Where the
    platform has no fcntl, edits are not locked.)"""
    try:
        import fcntl
    except ImportError:  # pragma: no cover - Windows
        yield
        return
    fd = os.open(path + ".lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # (closing releases the lock)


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
    fd, tmp = tempfile.mkstemp(prefix=".keys-", dir=os.path.dirname(os.path.abspath(path)))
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
               cert_cn: str | None = None, cert_dn: str | None = None) -> tuple[str, dict]:
    """Add a key to the file (created if missing). Returns (the token, shown once; the entry as written)."""
    scopes = sorted(set(scopes))
    bad = set(scopes) - SCOPES
    if not scopes or bad:
        raise KeyFileError(f"scopes must be some of {sorted(SCOPES)}" + (f", not {sorted(bad)}" if bad else ""))
    with _locked(path):
        doc = _load_doc(path)
        ids = {k.get("id") for k in doc["keys"]}
        kid = "key_" + secrets.token_hex(6)
        while kid in ids:
            kid = "key_" + secrets.token_hex(6)
        token = new_token()
        entry = {"id": kid, "name": name, "sha256": token_sha256(token), "scopes": scopes,
                 "expires": format_time(expires) if expires is not None else None, "disabled": False,
                 "cert_cn": cert_cn, "cert_dn": cert_dn}
        doc["keys"].append(entry)
        parse_keys(json.dumps(doc))  # a cert_cn or cert_dn the server would refuse is refused here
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
    with _locked(path):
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
