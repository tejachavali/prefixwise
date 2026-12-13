"""An auth plugin for tests/test_auth.py, loaded by `--auth-plugin fake_authenticator:from_env`.

It is written only against prefixwise.auth's public names, as a plugin outside this repository would be. Tokens and
what they map to come from FAKE_AUTH_TOKENS (JSON: token -> {"key_id", "scopes", "org"}). With FAKE_AUDIT_FILE set,
audit() appends each event there as a JSON line after sleeping FAKE_AUDIT_SLEEP seconds; with FAKE_AUDIT_RAISE set, it
raises after writing."""

import json
import os
import time
from dataclasses import asdict

from prefixwise.auth import AuditEvent, AuthError, AuthRequest, Principal


class FakeAuthenticator:
    def __init__(self, tokens: dict):
        self.tokens = tokens

    def authenticate(self, request: AuthRequest) -> Principal | None:
        token = request.headers.get("x-fake-token")
        if token is None:
            bearer = request.headers.get("Authorization") or ""
            token = bearer[7:] if bearer.startswith("Bearer fake-") else None
        if token == "fake-limited":
            raise AuthError(429, "rate_limited", "slow down", retry_after=2.5)
        if token == "fake-stale":
            raise AuthError(503, "store_stale", "the key store could not be refreshed", retry_after=5)
        if token == "fake-crash":
            raise RuntimeError("the identity provider's answer did not parse")
        found = self.tokens.get(token) if token else None
        if found is None:
            return None
        return Principal(found["key_id"], frozenset(found["scopes"]), org=found.get("org"), via="fake",
                         subject=found["key_id"])

    def audit(self, event: AuditEvent) -> None:
        path = os.environ.get("FAKE_AUDIT_FILE")
        if not path:
            return
        time.sleep(float(os.environ.get("FAKE_AUDIT_SLEEP", "0")))
        with open(path, "a") as f:
            f.write(json.dumps(asdict(event)) + "\n")
        if os.environ.get("FAKE_AUDIT_RAISE"):
            raise RuntimeError("the audit sink is down")


def from_env() -> FakeAuthenticator:
    return FakeAuthenticator(json.loads(os.environ.get("FAKE_AUTH_TOKENS", "{}")))


def broken() -> FakeAuthenticator:
    raise RuntimeError("cannot reach the identity provider")


def not_an_authenticator():
    return object()
