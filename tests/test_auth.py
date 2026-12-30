"""Auth on `prefixwise serve` and `prefixwise collect`: scoped keys, Bearer, the legacy token, TLS, Unix sockets.

Every test starts the real command (a subprocess, as a user starts it) and talks to it over a real socket. The seams:
the HTTP surface of both servers (status, error code, what reaches the upstream), `prefixwise keys`, and
`prefixwise.auth`'s public names that a plugin is written against. Tokens here are made up for the test."""

import dataclasses
import hashlib
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent


def sha(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


TOKENS = {scope: f"pwk_test-{scope}-0123456789abcdef" for scope in ("proxy", "ingest", "read", "admin")}


def key(kid, token, scopes, **extra):
    return {"id": kid, "name": f"{kid} key", "sha256": sha(token), "scopes": scopes, "expires": None,
            "disabled": False, "cert_cn": None, "cert_dn": None, **extra}


def write_keys(path: Path, keys: list) -> Path:
    path.write_text(json.dumps({"keys": keys}))
    os.chmod(path, 0o600)
    return path


def scoped_keys(tmp_path) -> Path:
    return write_keys(tmp_path / "keys.json", [key(s, t, [s]) for s, t in TOKENS.items()])


def env_for(tmp_path, **extra):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("PREFIXWISE_") and k not in ("ANTHROPIC_BASE_URL", "OPENAI_BASE_URL")}
    env.update({"PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(TESTS)]), "PYTHONUNBUFFERED": "1",
                "HOME": str(tmp_path)})
    env.update(extra)
    return env


BANNER = re.compile(r"Prefixwise (?:proxy|collector) on ((?:https?://\S+)|(?:unix:\S+))")


class Server:
    """A `prefixwise serve|collect` subprocess, started and read until its banner names where it listens."""

    def __init__(self, tmp_path, *args, command="serve", env=None):
        argv = [sys.executable, "-m", "prefixwise", command, *args]
        if not any(a.startswith("--unix-socket") for a in args) and "--port" not in args:
            argv += ["--port", "0"]
        if command == "serve" and "--upstream" not in args:
            argv.append("--mock")
        self.proc = subprocess.Popen(argv, cwd=tmp_path, env=env_for(tmp_path, **(env or {})), text=True,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.lines: list[str] = []
        self.url = None
        watchdog = threading.Timer(30, self.proc.kill)
        watchdog.start()
        try:
            for line in self.proc.stdout:
                self.lines.append(line)
                m = BANNER.search(line)
                if m:
                    self.url = m.group(1)
                    break
        finally:
            watchdog.cancel()
        if self.url is None:
            self.proc.kill()
            raise AssertionError("no banner:\n" + "".join(self.lines))
        threading.Thread(target=self._drain, daemon=True).start()

    def _drain(self):
        for line in self.proc.stdout:
            self.lines.append(line)

    @property
    def output(self) -> str:
        return "".join(self.lines)

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()

    def request(self, method, path, headers=None, body=None, token=None, bearer=None, context=None):
        headers = dict(headers or {})
        if token:
            headers["X-Prefixwise-Token"] = token
        if bearer:
            headers["Authorization"] = f"Bearer {bearer}"
        data = json.dumps(body).encode() if isinstance(body, (dict, list)) else body
        if data is not None:
            headers.setdefault("Content-Type", "application/json")
        return call(self.url, method, path, headers, data, context=context)


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path, timeout=10):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


def call(url, method, path, headers=None, data=None, context=None, timeout=10):
    """(status, parsed JSON or raw bytes, response headers)."""
    if url.startswith("unix:"):
        conn = _UnixConnection(url[len("unix:"):], timeout=timeout)
    else:
        parts = urllib.parse.urlsplit(url)
        if parts.scheme == "https":
            conn = http.client.HTTPSConnection(parts.hostname, parts.port, timeout=timeout, context=context)
        else:
            conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)
    try:
        conn.request(method, path, body=data, headers=headers or {})
        resp = conn.getresponse()
        raw = resp.read()
        try:
            payload = json.loads(raw) if raw else None
        except ValueError:
            payload = raw
        return resp.status, payload, dict(resp.getheaders())
    finally:
        conn.close()


def code_of(payload) -> str | None:
    return (payload or {}).get("error", {}).get("code") if isinstance(payload, dict) else None


# -- scopes per route --------------------------------------------------------------------------------------------

TURN = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}

# Every route a Prefixwise server answers, the scope it needs, and a request to send it.
ROUTE_CASES = [
    ("GET", "/metrics", None, "read"),
    ("GET", "/engine", None, "read"),
    ("GET", "/ledger", None, "read"),
    ("GET", "/requests/nope", None, "read"),
    ("GET", "/api/v1", None, "read"),
    ("GET", "/api/v1/metrics", None, "read"),
    ("GET", "/api/v1/summary", None, "read"),
    ("GET", "/api/v1/breakdown?by=cause", None, "read"),
    ("GET", "/api/v1/timeseries", None, "read"),
    ("GET", "/api/v1/requests", None, "read"),
    ("GET", "/api/v1/requests/nope", None, "read"),
    ("GET", "/api/v1/sessions/latest/turns", None, "read"),
    ("GET", "/api/v1/fixes", None, "read"),
    ("GET", "/api/v1/findings", None, "read"),
    ("GET", "/api/v1/apps", None, "read"),
    ("GET", "/api/v1/apps/sample/observe", None, "read"),
    ("GET", "/api/v1/prices", None, "read"),
    ("POST", "/api/v1/explain", {"previous": TURN, "current": TURN}, "read"),
    ("POST", "/api/v1/check/scenario", {"name": "x"}, "admin"),
    ("POST", "/api/v1/ingest", {"records": []}, "ingest"),
    ("POST", "/api/v1/copies", [], "ingest"),
    ("POST", "/api/v1/tasks", {"task_id": "t", "success": True}, "ingest"),
    ("POST", "/tasks", {"task_id": "t", "success": True}, "ingest"),
    ("POST", "/api/v1/something-new", {}, "admin"),
    ("POST", "/v1/chat/completions", TURN, "proxy"),
    ("POST", "/v1/messages", {**TURN, "max_tokens": 5}, "proxy"),
    ("POST", "/v1/responses", {"model": "m", "input": "hi"}, "proxy"),
    ("POST", "/v1/embeddings", {"model": "m", "input": "hi"}, "proxy"),
    ("GET", "/v1/models", None, "proxy"),
    ("DELETE", "/v1/files/f", None, "proxy"),
]


@pytest.fixture(scope="module")
def scoped(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("scoped")
    server = Server(tmp, "--keys-file", str(scoped_keys(tmp)))
    yield server
    server.stop()


@pytest.mark.parametrize("method,path,body,scope", ROUTE_CASES, ids=[f"{m} {p}" for m, p, _, _ in ROUTE_CASES])
def test_each_route_takes_exactly_its_scope_or_admin(scoped, method, path, body, scope):
    for held, token in TOKENS.items():
        status, payload, _ = scoped.request(method, path, body=body, token=token)
        if held in (scope, "admin"):
            assert status not in (401, 403), (held, status, payload)
        else:
            assert (status, code_of(payload)) == (403, "insufficient_scope"), (held, status, payload)
    status, payload, _ = scoped.request(method, path, body=body)
    assert (status, code_of(payload)) == (401, "unauthenticated")


def test_health_stays_open(scoped):
    assert scoped.request("GET", "/health")[0] == 200
    assert scoped.request("HEAD", "/health")[0] == 200


def test_the_route_table_in_the_code_is_the_one_in_the_api_docs():
    from prefixwise.auth import ROUTES

    text = (ROOT / "docs" / "API.md").read_text()
    table = re.findall(r"^\| `(\S+) ([^`]+)` \| (\w+) \| (\w+) \|", text, re.M)
    assert [(m, p, None if s == "open" else s, o) for m, p, s, o in table] == list(ROUTES)


def test_the_scopes_named_for_each_case_are_the_code_s():
    from prefixwise.auth import route_for

    for method, path, _, scope in ROUTE_CASES:
        assert route_for(method, path.partition("?")[0]).scope == scope, (method, path)


# -- Bearer ------------------------------------------------------------------------------------------------------

def test_bearer_is_a_credential_on_prefixwise_s_own_routes(scoped):
    assert scoped.request("GET", "/api/v1/summary", bearer=TOKENS["read"])[0] == 200
    assert scoped.request("GET", "/metrics", bearer=TOKENS["read"])[0] == 200
    status, payload, _ = scoped.request("POST", "/api/v1/ingest", body={"records": []}, bearer=TOKENS["read"])
    assert (status, code_of(payload)) == (403, "insufficient_scope")


def test_bearer_is_never_taken_as_a_credential_on_a_proxied_route(scoped):
    status, payload, _ = scoped.request("POST", "/v1/chat/completions", body=TURN, bearer=TOKENS["admin"])
    assert (status, code_of(payload)) == (401, "unauthenticated")


class _Upstream(BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *a):
        pass

    def _answer(self):
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        type(self).seen.append((self.command, self.path, self.headers.get("Authorization"),
                                self.headers.get("X-Prefixwise-Token")))
        body = json.dumps({"id": "c1", "object": "chat.completion", "model": "m",
                           "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                                        "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = do_DELETE = _answer


@pytest.fixture
def upstream():
    _Upstream.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", _Upstream.seen
    server.shutdown()


def test_the_client_s_authorization_reaches_the_provider_untouched(tmp_path, upstream):
    url, seen = upstream
    server = Server(tmp_path, "--keys-file", str(scoped_keys(tmp_path)), "--upstream", url, "--engine", "none")
    try:
        provider_key = "sk-provider-key-for-the-test"
        for method, path, body in (("POST", "/v1/chat/completions", TURN), ("POST", "/v1/embeddings", {"input": "x"}),
                                   ("GET", "/v1/models", None)):
            status, payload, _ = server.request(method, path, body=body, token=TOKENS["proxy"],
                                                bearer=provider_key)
            assert status == 200, payload
        assert [s[2] for s in seen] == [f"Bearer {provider_key}"] * 3
        assert [s[3] for s in seen] == [None] * 3  # Prefixwise's own credential is never forwarded
    finally:
        server.stop()


# -- the legacy token --------------------------------------------------------------------------------------------

def test_the_legacy_token_works_as_before_with_every_scope(tmp_path):
    server = Server(tmp_path, env={"PREFIXWISE_AUTH_TOKEN": "s3cret-legacy"})
    try:
        assert server.request("POST", "/v1/chat/completions", body=TURN)[0] == 401
        assert server.request("GET", "/ledger", token="nope")[0] == 401
        assert server.request("GET", "/ledger", token="s3cret-legacy")[0] == 200
        assert server.request("GET", "/metrics", bearer="s3cret-legacy")[0] == 200
        assert server.request("GET", "/health")[0] == 200
        assert server.request("POST", "/v1/chat/completions", body=TURN, token="s3cret-legacy")[0] == 200
        assert server.request("POST", "/api/v1/ingest", body={"records": []}, token="s3cret-legacy")[0] == 200
        assert "s3cret-legacy" not in server.output
    finally:
        server.stop()


def test_keys_and_the_legacy_token_work_side_by_side(tmp_path):
    server = Server(tmp_path, "--keys-file", str(scoped_keys(tmp_path)), env={"PREFIXWISE_AUTH_TOKEN": "s3cret"})
    try:
        assert server.request("GET", "/api/v1/summary", token="s3cret")[0] == 200
        assert server.request("GET", "/api/v1/summary", token=TOKENS["read"])[0] == 200
        assert server.request("GET", "/api/v1/summary", token="neither")[0] == 401
    finally:
        server.stop()


# -- the key file: reloads, expiry, revocation --------------------------------------------------------------------

def until(check, seconds=5.0):
    """True once check() is; False after `seconds`. A connection refused or dropped on the way counts as not yet (a
    server sheds idle connections, and a closed socket is counted for a moment after)."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            if check():
                return True
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(0.05)
    return False


def status_with(server, token):
    return server.request("GET", "/api/v1/summary", token=token)[0]


def test_a_changed_key_file_is_read_again_within_a_second_or_two(tmp_path):
    path = write_keys(tmp_path / "keys.json", [key("a", "pwk_test-a", ["read"])])
    server = Server(tmp_path, "--keys-file", str(path))
    try:
        assert status_with(server, "pwk_test-a") == 200
        assert status_with(server, "pwk_test-b") == 401
        write_keys(path, [key("a", "pwk_test-a", ["read"]), key("b", "pwk_test-b", ["read"])])
        assert until(lambda: status_with(server, "pwk_test-b") == 200)
        assert status_with(server, "pwk_test-a") == 200  # rotation: old and new both work in between
    finally:
        server.stop()
    assert "pwk_test" not in server.output


def test_sighup_reads_the_key_file_again(tmp_path):
    path = write_keys(tmp_path / "keys.json", [key("a", "pwk_test-aaaa", ["read"])])
    before = os.stat(path)
    server = Server(tmp_path, "--keys-file", str(path))
    try:
        # The same size and mtime, written in place: the mtime check cannot see it; only SIGHUP can.
        write_keys(path, [key("a", "pwk_test-bbbb", ["read"])])
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        time.sleep(1.5)
        assert status_with(server, "pwk_test-bbbb") == 401
        server.proc.send_signal(signal.SIGHUP)
        assert until(lambda: status_with(server, "pwk_test-bbbb") == 200)
        assert status_with(server, "pwk_test-aaaa") == 401
    finally:
        server.stop()


def test_a_broken_key_file_keeps_the_keys_loaded_before_and_says_so_once(tmp_path):
    path = write_keys(tmp_path / "keys.json", [key("a", "pwk_test-a", ["read"])])
    server = Server(tmp_path, "--keys-file", str(path))
    try:
        path.write_text('{"keys": [')  # half-written
        server.proc.send_signal(signal.SIGHUP)
        assert until(lambda: "not reloaded" in server.output)
        server.proc.send_signal(signal.SIGHUP)
        path.write_text(json.dumps({"keys": [key("a", "pwk_test-a", ["nonsense"])]}))
        time.sleep(1.5)
        assert status_with(server, "pwk_test-a") == 200
        assert server.output.count("not reloaded") == 1
        assert "still using the 1 key(s)" in server.output
    finally:
        server.stop()


def test_an_expired_key_and_a_revoked_key_are_refused_with_their_own_codes(tmp_path):
    path = write_keys(tmp_path / "keys.json", [
        key("old", "pwk_test-old", ["read"], expires="2020-01-01T00:00:00Z"),
        key("off", "pwk_test-off", ["read"], disabled=True),
        key("later", "pwk_test-later", ["read"], expires="2999-01-01T00:00:00Z")])
    server = Server(tmp_path, "--keys-file", str(path))
    try:
        status, payload, _ = server.request("GET", "/api/v1/summary", token="pwk_test-old")
        assert (status, code_of(payload)) == (401, "key_expired")
        status, payload, _ = server.request("GET", "/api/v1/summary", token="pwk_test-off")
        assert (status, code_of(payload)) == (401, "key_disabled")
        assert status_with(server, "pwk_test-later") == 200
    finally:
        server.stop()


@pytest.mark.parametrize("bad,needle", [
    ({"keys": [{"id": "a", "sha256": "x" * 64, "scopes": ["read"]}]}, "sha256"),
    ({"keys": [key("a", "t", ["root"])]}, "unknown ['root']"),
    ({"keys": [key("a", "t", ["read"], org="acme")]}, "no org field"),
    ({"keys": [key("a", "t", ["read"]), key("a", "u", ["read"])]}, "repeated"),
    ({"keys": [key("a", "t", ["read"], cert_cn="r"), key("b", "u", ["read"], cert_cn="r")]}, "another key's"),
    ({"keys": [key("a", "t", ["read"]), key("b", "t", ["admin"])]}, "sha256 is another key's"),
    ({"keys": [key("a", "t", ["read"], cert_cn="CN=svc,O=Example")]}, "cert_cn cannot hold"),
    ({"keys": [key("a", "t", ["read"], cert_dn="not a name")]}, "cert_dn is not"),
    ([], 'expected {"keys"'),
])
def test_a_key_file_the_server_cannot_use_stops_it_at_start(tmp_path, bad, needle):
    path = tmp_path / "keys.json"
    path.write_text(json.dumps(bad))
    out = subprocess.run([sys.executable, "-m", "prefixwise", "serve", "--mock", "--port", "0", "--keys-file",
                          str(path)], cwd=tmp_path, env=env_for(tmp_path), capture_output=True, text=True, timeout=60)
    assert out.returncode != 0 and needle in out.stderr, out.stderr


def test_a_key_file_others_can_read_gets_a_warning(tmp_path):
    path = scoped_keys(tmp_path)
    os.chmod(path, 0o644)
    server = Server(tmp_path, "--keys-file", str(path))
    server.stop()
    assert "readable by group or others (mode 0644)" in server.output


# -- prefixwise keys --------------------------------------------------------------------------------------------

def keys_cli(tmp_path, *args, env=None):
    return subprocess.run([sys.executable, "-m", "prefixwise", "keys", *args], cwd=tmp_path,
                          env=env_for(tmp_path, **(env or {})), capture_output=True, text=True, timeout=60)


def test_keys_new_prints_the_token_once_and_stores_only_its_digest(tmp_path):
    out = keys_cli(tmp_path, "new", "--name", "router", "--scope", "ingest", "--scope", "read", "--expires", "90d")
    assert out.returncode == 0, out.stderr
    token = out.stdout.strip()
    assert re.fullmatch(r"pwk_[A-Za-z0-9_-]{43}", token)
    path = tmp_path / "prefixwise-keys.json"
    assert oct(os.stat(path).st_mode & 0o777) == "0o600"
    text = path.read_text()
    assert token not in text and sha(token) in text
    (entry,) = json.loads(text)["keys"]
    assert entry["name"] == "router" and entry["scopes"] == ["ingest", "read"] and entry["disabled"] is False
    days = (time.mktime(time.strptime(entry["expires"], "%Y-%m-%dT%H:%M:%SZ")) - time.mktime(time.gmtime())) / 86400
    assert 89 < days < 91
    # written in place by a rename: no temporary file left (the lock file that serialises edits stays)
    assert not (set(tmp_path.iterdir()) - {path, tmp_path / "prefixwise-keys.json.lock"})


def test_keys_list_shows_each_key_and_never_a_secret(tmp_path):
    first = keys_cli(tmp_path, "new", "--name", "router", "--scope", "proxy").stdout.strip()
    keys_cli(tmp_path, "new", "--name", "grafana", "--scope", "read")
    keys_cli(tmp_path, "new", "--name", "svc", "--scope", "read", "--cert-cn", "svc-a")
    keys_cli(tmp_path, "new", "--name", "svc2", "--scope", "read", "--cert-dn", "CN=svc-b,O=Example")
    listed = keys_cli(tmp_path, "list")
    assert listed.returncode == 0
    assert "router" in listed.stdout and "grafana" in listed.stdout and "active" in listed.stdout
    assert "cert_cn: svc-a" in listed.stdout and "cert_dn: CN=svc-b,O=Example" in listed.stdout
    assert first not in listed.stdout and sha(first) not in listed.stdout


def test_rotation_new_key_then_revoke_the_old_one_on_a_running_server(tmp_path):
    path = tmp_path / "keys.json"
    env = {"PREFIXWISE_KEYS_FILE": str(path)}
    old = keys_cli(tmp_path, "new", "--name", "router", "--scope", "read", env=env).stdout.strip()
    server = Server(tmp_path, env=env)
    try:
        assert status_with(server, old) == 200
        new = keys_cli(tmp_path, "new", "--name", "router-2", "--scope", "read", env=env).stdout.strip()
        assert until(lambda: status_with(server, new) == 200)
        assert status_with(server, old) == 200
        old_id = next(k["id"] for k in json.loads(path.read_text())["keys"] if k["name"] == "router")
        assert keys_cli(tmp_path, "revoke", old_id, env=env).returncode == 0
        assert until(lambda: status_with(server, old) == 401)
        assert status_with(server, new) == 200
        assert "revoked" in keys_cli(tmp_path, "list", env=env).stdout
    finally:
        server.stop()
    assert old not in server.output and new not in server.output


def test_revoking_an_unknown_key_says_so(tmp_path):
    keys_cli(tmp_path, "new", "--name", "a", "--scope", "read")
    out = keys_cli(tmp_path, "revoke", "key_nope")
    assert out.returncode != 0 and "no key key_nope" in out.stderr


# -- plugins and org binding ------------------------------------------------------------------------------------

PLUGIN = "fake_authenticator:from_env"
FAKE_TOKENS = {
    "fake-acme": {"key_id": "acme-router", "scopes": ["proxy", "ingest", "read"], "org": "acme"},
    "fake-admin": {"key_id": "platform", "scopes": ["admin"]},
    "fake-globex": {"key_id": "globex-router", "scopes": ["proxy", "ingest", "read"], "org": "globex"},
    "fake-reader": {"key_id": "acme-dashboard", "scopes": ["read"], "org": "acme"},
}


def plugin_env(**extra):
    return {"FAKE_AUTH_TOKENS": json.dumps(FAKE_TOKENS), "PREFIXWISE_INTAKE_WINDOW": "0", **extra}


def acme(server, method, path, body=None, headers=None):
    return server.request(method, path, body=body, headers={"X-Fake-Token": "fake-acme", **(headers or {})})


def admin(server, method, path, body=None, headers=None):
    return server.request(method, path, body=body, headers={"X-Fake-Token": "fake-admin", **(headers or {})})


@pytest.fixture(scope="module")
def org_proxy(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("org")
    server = Server(tmp, "--auth-plugin", PLUGIN, env=plugin_env())
    # One request recorded for acme (claiming beta: the key's org wins), one for beta, by a key bound to no org.
    for who, session, org in ((acme, "s-acme", "beta"), (admin, "s-beta", "beta")):
        status, _, headers = who(server, "POST", "/v1/chat/completions", TURN,
                                 {"X-Prefixwise-Session-Id": session, "X-Prefixwise-Org": org})
        assert status == 200
    yield server
    server.stop()


def request_rows(server, who):
    status, payload, _ = who(server, "GET", "/api/v1/requests")
    assert status == 200, payload
    return payload["requests"]


def test_a_proxied_request_is_recorded_under_the_key_s_org_whatever_the_client_says(org_proxy):
    assert until(lambda: len(request_rows(org_proxy, admin)) == 2)
    rows = {r["session_id"]: r["org"] for r in request_rows(org_proxy, admin)}
    assert rows == {"s-acme": "acme", "s-beta": "beta"}


def test_an_org_bound_key_reads_only_its_org(org_proxy):
    assert until(lambda: len(request_rows(org_proxy, admin)) == 2)
    assert [r["session_id"] for r in request_rows(org_proxy, acme)] == ["s-acme"]
    status, payload, _ = acme(org_proxy, "GET", "/api/v1/summary?metrics=requests")
    assert (status, payload["summary"]["requests"]) == (200, 1)
    status, payload, _ = acme(org_proxy, "GET", "/api/v1/breakdown?by=session&metrics=requests")
    assert [r["session"] for r in payload["rows"]] == ["s-acme"]
    beta_id = next(r["request_id"] for r in request_rows(org_proxy, admin) if r["org"] == "beta")
    assert acme(org_proxy, "GET", f"/api/v1/requests/{beta_id}")[0] == 404
    assert acme(org_proxy, "GET", f"/requests/{beta_id}")[0] == 404
    assert admin(org_proxy, "GET", f"/api/v1/requests/{beta_id}")[0] == 200
    assert acme(org_proxy, "GET", "/api/v1/sessions/s-beta/turns")[0] == 404
    status, payload, _ = acme(org_proxy, "GET", "/api/v1/sessions/latest/turns")
    assert (status, payload["session_id"]) == (200, "s-acme")


@pytest.mark.parametrize("path", ["/api/v1/summary?org=beta", "/api/v1/requests?org=beta&limit=5",
                                  "/api/v1/breakdown?by=cause&org="])
def test_an_org_bound_key_naming_another_org_is_refused(org_proxy, path):
    status, payload, _ = acme(org_proxy, "GET", path)
    assert (status, code_of(payload)) == (403, "org_mismatch")
    assert acme(org_proxy, "GET", "/api/v1/summary?org=acme")[0] == 200


@pytest.mark.parametrize("method,path,body", [("GET", "/ledger", None), ("GET", "/metrics", None),
                                              ("GET", "/api/v1/fixes", None), ("GET", "/api/v1/findings", None),
                                              ("POST", "/tasks", {"task_id": "t", "success": True})])
def test_an_org_bound_key_is_refused_what_covers_every_org(org_proxy, method, path, body):
    status, payload, _ = acme(org_proxy, method, path, body)
    assert (status, code_of(payload)) == (403, "org_mismatch")
    assert admin(org_proxy, method, path, body)[0] == 200


def test_a_plugin_may_refuse_with_its_own_status_and_retry_after(org_proxy):
    status, payload, headers = org_proxy.request("GET", "/api/v1/summary", headers={"X-Fake-Token": "fake-limited"})
    assert (status, code_of(payload), headers.get("Retry-After")) == (429, "rate_limited", "3")


def test_a_plugin_sees_bearer_on_prefixwise_s_routes_only(org_proxy):
    assert org_proxy.request("GET", "/api/v1/summary", bearer="fake-admin")[0] == 200
    status, payload, _ = org_proxy.request("POST", "/v1/chat/completions", body=TURN, bearer="fake-admin")
    assert (status, code_of(payload)) == (401, "unauthenticated")


@pytest.fixture
def org_collector(tmp_path):
    server = Server(tmp_path, "--auth-plugin", PLUGIN, command="collect", env=plugin_env())
    yield server
    server.stop()


def copies(*orgs):
    from test_intake import _lines

    lines = _lines()
    out = []
    for i, org in enumerate(orgs):
        copy = json.loads(json.dumps(lines[i % 2]))
        copy["request_headers"]["x-prefixwise-session-id"] = f"c{i}"
        if org == "header:beta":
            copy["request_headers"]["X-Prefixwise-Org"] = "beta"
        elif org:
            copy["org"] = org
        out.append(copy)
    return out


def test_copies_sent_with_an_org_bound_key_get_its_org(org_collector):
    status, payload, _ = acme(org_collector, "POST", "/api/v1/copies", copies(None, "acme"))
    assert (status, payload["queued"]) == (202, 2), payload
    assert until(lambda: len(request_rows(org_collector, admin)) == 2)
    assert {r["org"] for r in request_rows(org_collector, admin)} == {"acme"}


@pytest.mark.parametrize("other", ["beta", "header:beta"])
def test_copies_naming_another_org_are_refused_whole(org_collector, other):
    status, payload, _ = acme(org_collector, "POST", "/api/v1/copies", copies(None, other))
    assert (status, code_of(payload)) == (403, "org_mismatch")
    status, health, _ = org_collector.request("GET", "/health")
    assert health["intake"]["received"] == 0


def test_records_sent_with_an_org_bound_key_get_its_org_or_are_refused_whole(org_collector):
    from prefixwise.records import TurnRecord

    def record(rid, org=None):  # a failure record: its owner travels on a block of its own, with no prompt
        return TurnRecord(provider="openai", api="chat", model="gpt-5.6", session_id="s", agent_id="a",
                          request_id=rid, org=org, error="upstream_error", status=500).to_dict()

    batch = {"records": [record("r1"), record("r2", "beta")]}
    status, payload, _ = acme(org_collector, "POST", "/api/v1/ingest", batch)
    assert (status, code_of(payload)) == (403, "org_mismatch")
    assert admin(org_collector, "GET", "/api/v1/requests")[1]["requests"] == []
    batch = {"records": [record("r1"), record("r2", "acme")]}
    status, payload, _ = acme(org_collector, "POST", "/api/v1/ingest", batch)
    assert (status, payload["accepted"]) == (200, 2)
    assert {r["org"] for r in request_rows(org_collector, admin)} == {"acme"}


@pytest.mark.parametrize("plugin,needle", [
    ("fake_authenticator:broken", "RuntimeError: cannot reach the identity provider"),
    ("fake_authenticator:not_an_authenticator", "no authenticate(request)"),
    ("fake_authenticator:missing", "AttributeError"),
    ("no_such_module:from_env", "ModuleNotFoundError"),
    ("not-installed", "no entry point 'not-installed' in group prefixwise.auth"),
])
def test_a_plugin_that_does_not_load_stops_the_server_with_a_message(tmp_path, plugin, needle):
    out = subprocess.run([sys.executable, "-m", "prefixwise", "serve", "--mock", "--port", "0",
                          "--auth-plugin", plugin],
                         cwd=tmp_path, env=env_for(tmp_path), capture_output=True, text=True, timeout=60)
    assert out.returncode != 0
    assert f"--auth-plugin {plugin}: could not load it" in out.stderr and needle in out.stderr, out.stderr


def test_a_plugin_registered_as_an_entry_point_is_found_by_name(tmp_path):
    dist = tmp_path / "site" / "fake_auth_plugin-1.0.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: fake-auth-plugin\nVersion: 1.0\n")
    (dist / "entry_points.txt").write_text("[prefixwise.auth]\nfake = fake_authenticator:from_env\n")
    env = plugin_env(PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(TESTS), str(tmp_path / "site")]))
    server = Server(tmp_path, "--auth-plugin", "fake", env=env)
    try:
        assert admin(server, "GET", "/api/v1/summary")[0] == 200
        assert server.request("GET", "/api/v1/summary")[0] == 401
    finally:
        server.stop()


# -- audit ------------------------------------------------------------------------------------------------------

def test_the_audit_hook_runs_after_the_response_and_off_the_request_path(tmp_path):
    log = tmp_path / "audit.jsonl"
    server = Server(tmp_path, "--auth-plugin", PLUGIN, env=plugin_env(FAKE_AUDIT_FILE=str(log), FAKE_AUDIT_SLEEP="1"))
    try:
        started = time.monotonic()
        assert admin(server, "GET", "/api/v1/summary?since=24h")[0] == 200
        assert server.request("GET", "/api/v1/summary", headers={"X-Fake-Token": "wrong"})[0] == 401
        assert time.monotonic() - started < 0.9  # neither waited on the hook's second of sleep
        assert until(lambda: log.exists() and len(log.read_text().splitlines()) == 2, seconds=10)
        events = [json.loads(line) for line in log.read_text().splitlines()]
        assert [(e["key_id"], e["via"], e["method"], e["path"], e["status"]) for e in events] == [
            ("platform", "fake", "GET", "/api/v1/summary", 200), (None, None, "GET", "/api/v1/summary", 401)]
        assert events[0]["remote_addr"] == "127.0.0.1" and events[0]["org"] is None
        assert "since" not in log.read_text() and "fake-admin" not in log.read_text()
        server.request("GET", "/health")
        time.sleep(1.2)
        assert len(log.read_text().splitlines()) == 2  # /health is open: no event
    finally:
        server.stop()


def test_what_the_audit_hook_raises_is_counted_in_metrics(tmp_path):
    log = tmp_path / "audit.jsonl"
    server = Server(tmp_path, "--auth-plugin", PLUGIN, env=plugin_env(FAKE_AUDIT_FILE=str(log), FAKE_AUDIT_RAISE="1"))
    try:
        for _ in range(3):
            assert admin(server, "GET", "/api/v1/summary")[0] == 200

        def errors():
            text = admin(server, "GET", "/metrics")[1].decode()
            return int(re.search(r"^prefixwise_auth_audit_errors_total (\d+)", text, re.M).group(1))
        assert until(lambda: errors() >= 3)
        assert admin(server, "GET", "/api/v1/summary")[0] == 200  # and serving goes on
    finally:
        server.stop()


# -- TLS and mTLS -----------------------------------------------------------------------------------------------

def _pki_cryptography(folder: Path, clients: dict) -> None:
    import datetime as dt

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    now = dt.datetime.now(dt.timezone.utc)

    oids = {"CN": NameOID.COMMON_NAME, "O": NameOID.ORGANIZATION_NAME}

    def name(subject):
        return x509.Name([x509.NameAttribute(oids[a], v) for a, v in subject])

    def save(stem, key, cert):
        (folder / f"{stem}.key").write_bytes(key.private_bytes(serialization.Encoding.PEM,
                                                               serialization.PrivateFormat.PKCS8,
                                                               serialization.NoEncryption()))
        (folder / f"{stem}.pem").write_bytes(cert.public_bytes(serialization.Encoding.PEM))

    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca = (x509.CertificateBuilder().subject_name(name([("CN", "test-ca")])).issuer_name(name([("CN", "test-ca")]))
          .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
          .not_valid_before(now - dt.timedelta(minutes=5)).not_valid_after(now + dt.timedelta(days=1))
          .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
          .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True,
                                       content_commitment=False, key_encipherment=False, data_encipherment=False,
                                       key_agreement=False, encipher_only=False, decipher_only=False), critical=True)
          .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
          .sign(ca_key, hashes.SHA256()))
    save("ca", ca_key, ca)
    import ipaddress

    for stem, subject in {"server": SERVER_SUBJECT, **clients}.items():
        server = stem == "server"
        key = ec.generate_private_key(ec.SECP256R1())
        builder = (x509.CertificateBuilder().subject_name(name(subject)).issuer_name(ca.subject)
                   .public_key(key.public_key()).serial_number(x509.random_serial_number())
                   .not_valid_before(now - dt.timedelta(minutes=5)).not_valid_after(now + dt.timedelta(days=1))
                   .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),
                                  critical=False))
        if server:
            builder = builder.add_extension(x509.SubjectAlternativeName(
                [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
        save(stem, key, builder.sign(ca_key, hashes.SHA256()))


def _pki_openssl(folder: Path, clients: dict) -> None:
    def run(*args):
        subprocess.run(["openssl", *args], cwd=folder, check=True, capture_output=True)

    run("req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes", "-keyout", "ca.key",
        "-out", "ca.pem", "-days", "1", "-subj", "/CN=test-ca")
    for stem, subject in {"server": SERVER_SUBJECT, **clients}.items():
        if any(c in v for _, v in subject for c in "/=,") or [a for a, _ in subject].count("CN") > 1:
            continue  # made only with the cryptography package; the tests that need it skip
        server = stem == "server"
        subj = "".join(f"/{a}={v}" for a, v in subject)
        run("req", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes", "-keyout", f"{stem}.key",
            "-out", f"{stem}.csr", "-subj", subj)
        ext = folder / f"{stem}.ext"
        ext.write_text("subjectAltName=DNS:localhost,IP:127.0.0.1\n" if server else "basicConstraints=CA:FALSE\n")
        run("x509", "-req", "-in", f"{stem}.csr", "-CA", "ca.pem", "-CAkey", "ca.key", "-CAcreateserial",
            "-out", f"{stem}.pem", "-days", "1", "-extfile", ext.name)


SERVER_SUBJECT = [("CN", "localhost")]
CLIENTS = {"router": [("CN", "router")], "full": [("O", "Example"), ("CN", "router-full")],
           "stranger": [("CN", "stranger")],
           "dn_as_cn": [("CN", "CN=svc,O=Example")],  # a CN that reads like a whole subject
           "two_cn": [("CN", "router"), ("CN", "other")]}


@pytest.fixture(scope="module")
def pki(tmp_path_factory):
    """A throwaway CA, a server certificate for localhost and client certificates, made for this test run."""
    folder = tmp_path_factory.mktemp("pki")
    try:
        import cryptography  # noqa: F401
        _pki_cryptography(folder, CLIENTS)
    except ImportError:
        import shutil
        if not shutil.which("openssl"):
            pytest.skip("neither the cryptography package nor the openssl command is available")
        _pki_openssl(folder, CLIENTS)
    return folder


def client_context(pki, cert=None):
    import ssl

    if cert and not (pki / f"{cert}.pem").exists():
        pytest.skip(f"the {cert} certificate needs the cryptography package")
    context = ssl.create_default_context(cafile=str(pki / "ca.pem"))
    if cert:
        context.load_cert_chain(str(pki / f"{cert}.pem"), str(pki / f"{cert}.key"))
    return context


@pytest.fixture(scope="module")
def tls_server(pki, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tls")
    server = Server(tmp, "--keys-file", str(scoped_keys(tmp)), "--tls-cert", str(pki / "server.pem"),
                    "--tls-key", str(pki / "server.key"))
    yield server
    server.stop()


def test_tls_serves_https_and_the_banner_says_so(tls_server, pki):
    assert tls_server.url.startswith("https://127.0.0.1:")
    assert until(lambda: "tls:      TLS 1.2+" in tls_server.output)  # (printed after the banner line)
    status, _, _ = tls_server.request("GET", "/api/v1/summary", token=TOKENS["read"], context=client_context(pki))
    assert status == 200
    assert "without TLS" not in tls_server.output


def test_plain_http_to_a_tls_port_gets_no_answer(tls_server):
    with pytest.raises((http.client.HTTPException, OSError)):
        call(tls_server.url.replace("https://", "http://"), "GET", "/health", timeout=5)


def test_a_client_that_connects_and_sends_nothing_does_not_stop_the_next_one(tls_server, pki):
    port = int(tls_server.url.rsplit(":", 1)[1])
    idle = [socket.create_connection(("127.0.0.1", port)) for _ in range(3)]  # no ClientHello, ever
    try:
        started = time.monotonic()
        status, _, _ = tls_server.request("GET", "/health", context=client_context(pki))
        assert status == 200 and time.monotonic() - started < 3
    finally:
        for s in idle:
            s.close()


@pytest.fixture(scope="module")
def mtls_server(pki, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mtls")
    keys = write_keys(tmp / "keys.json", [key("router", "pwk_test-unused-1", ["read"], cert_cn="router"),
                                          key("full", "pwk_test-unused-2", ["ingest"],
                                              cert_dn="CN=router-full,O=Example"),
                                          key("svc", "pwk_test-unused-3", ["admin"], cert_dn="CN=svc,O=Example"),
                                          key("reader", "pwk_test-reader", ["read"])])
    server = Server(tmp, "--keys-file", str(keys), "--tls-cert", str(pki / "server.pem"), "--tls-key",
                    str(pki / "server.key"), "--tls-client-ca", str(pki / "ca.pem"))
    yield server
    server.stop()


def test_mtls_a_client_certificate_named_by_a_key_needs_no_token(mtls_server, pki):
    assert until(lambda: "client certificates required (mTLS)" in mtls_server.output)
    assert mtls_server.request("GET", "/api/v1/summary", context=client_context(pki, "router"))[0] == 200
    status, payload, _ = mtls_server.request("POST", "/api/v1/ingest", body={"records": []},
                                             context=client_context(pki, "router"))
    assert (status, code_of(payload)) == (403, "insufficient_scope")  # the key's scopes, not every scope


def test_mtls_matches_the_whole_rfc_4514_subject(mtls_server, pki):
    status, _, _ = mtls_server.request("POST", "/api/v1/ingest", body={"records": []},
                                       context=client_context(pki, "full"))
    assert status == 200


def test_mtls_a_certificate_no_key_names_still_needs_a_token(mtls_server, pki):
    assert mtls_server.request("GET", "/api/v1/summary", context=client_context(pki, "stranger"))[0] == 401
    assert mtls_server.request("GET", "/api/v1/summary", token="pwk_test-reader",
                               context=client_context(pki, "stranger"))[0] == 200


def test_mtls_a_client_without_a_certificate_is_refused_at_the_handshake(mtls_server, pki):
    import ssl

    with pytest.raises((ssl.SSLError, OSError, http.client.HTTPException)):
        mtls_server.request("GET", "/health", context=client_context(pki))


# -- a Unix socket ----------------------------------------------------------------------------------------------

def short_socket_path(tmp_path) -> str:
    """A socket path short enough for AF_UNIX (about 100 bytes), under the test's own directory if it fits."""
    path = str(tmp_path / "pw.sock")
    if len(path) < 100:
        return path
    import tempfile
    return os.path.join(tempfile.mkdtemp(prefix="pw"), "pw.sock")


needs_unix = pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="no Unix sockets here")


@needs_unix
def test_a_unix_socket_needs_no_token_and_is_owner_only(tmp_path):
    path = short_socket_path(tmp_path)
    server = Server(tmp_path, "--unix-socket", path)
    try:
        assert server.url == f"unix:{path}"
        assert oct(os.stat(path).st_mode & 0o777) == "0o600"
        assert server.request("POST", "/v1/chat/completions", body=TURN)[0] == 200
        assert server.request("GET", "/api/v1/summary")[0] == 200
        assert "without TLS" not in server.output  # nothing listens on the network
    finally:
        server.stop()
    assert not os.path.exists(path)  # removed on the way out


@needs_unix
def test_a_unix_socket_mode_can_be_widened(tmp_path):
    path = short_socket_path(tmp_path)
    server = Server(tmp_path, "--unix-socket", path, "--unix-socket-mode", "660")
    try:
        assert oct(os.stat(path).st_mode & 0o777) == "0o660"
    finally:
        server.stop()


@needs_unix
def test_keys_apply_on_a_unix_socket_when_configured(tmp_path):
    server = Server(tmp_path, "--unix-socket", short_socket_path(tmp_path), "--keys-file",
                    str(scoped_keys(tmp_path)))
    try:
        assert server.request("GET", "/api/v1/summary")[0] == 401
        assert server.request("GET", "/api/v1/summary", token=TOKENS["read"])[0] == 200
    finally:
        server.stop()


@needs_unix
def test_a_stale_socket_is_replaced_and_anything_else_is_left_alone(tmp_path):
    path = short_socket_path(tmp_path)
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(path)
    stale.close()  # the file stays; nothing listens: what a killed server leaves behind
    server = Server(tmp_path, "--unix-socket", path)
    try:
        assert server.request("GET", "/health")[0] == 200
        live = subprocess.run([sys.executable, "-m", "prefixwise", "serve", "--mock", "--unix-socket", path],
                              cwd=tmp_path, env=env_for(tmp_path), capture_output=True, text=True, timeout=60)
        assert live.returncode != 0 and "another server is listening" in live.stderr
        assert server.request("GET", "/health")[0] == 200  # the running server keeps its socket
    finally:
        server.stop()
    regular = Path(path)
    regular.write_text("not a socket")
    out = subprocess.run([sys.executable, "-m", "prefixwise", "serve", "--mock", "--unix-socket", path],
                         cwd=tmp_path, env=env_for(tmp_path), capture_output=True, text=True, timeout=60)
    assert out.returncode != 0 and "is not a socket: not removed" in out.stderr
    assert regular.read_text() == "not a socket"


# -- the exposure rule ------------------------------------------------------------------------------------------

def run_briefly(tmp_path, *args, env=None):
    """Start a command that should refuse to start (or stop it after its banner): (returncode, output)."""
    proc = subprocess.Popen([sys.executable, "-m", "prefixwise", *args], cwd=tmp_path,
                            env=env_for(tmp_path, **(env or {})),
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        out, _ = proc.communicate(timeout=4)
    except subprocess.TimeoutExpired:
        proc.terminate()
        out, _ = proc.communicate(timeout=10)
    return proc.returncode, out


def test_collecting_beyond_localhost_with_no_authenticator_is_refused(tmp_path):
    code, out = run_briefly(tmp_path, "collect", "--host", "0.0.0.0", "--port", "0")
    assert code != 0 and "refusing to collect on 0.0.0.0" in out


def test_any_authenticator_satisfies_the_exposure_rule_and_clear_text_is_warned_of(tmp_path):
    for args, env in (((), {"PREFIXWISE_KEYS_FILE": str(scoped_keys(tmp_path))}),
                      (("--auth-plugin", PLUGIN), plugin_env())):
        code, out = run_briefly(tmp_path, "collect", "--host", "0.0.0.0", "--port", "0", *args, env=env)
        assert "refusing" not in out and "Prefixwise collector on http://0.0.0.0:" in out, out
        assert out.count("without TLS: tokens, keys and requests travel in clear text") == 1


def test_beyond_localhost_with_tls_there_is_no_clear_text_warning(tmp_path, pki):
    code, out = run_briefly(tmp_path, "collect", "--host", "0.0.0.0", "--port", "0", "--keys-file",
                            str(scoped_keys(tmp_path)), "--tls-cert", str(pki / "server.pem"), "--tls-key",
                            str(pki / "server.key"))
    assert "Prefixwise collector on https://0.0.0.0:" in out and "clear text" not in out, out


def test_on_localhost_there_is_no_clear_text_warning(scoped):
    assert "clear text" not in scoped.output


def test_tls_files_that_do_not_load_stop_the_server(tmp_path):
    bogus = tmp_path / "bogus.pem"
    bogus.write_text("not a certificate")
    code, out = run_briefly(tmp_path, "serve", "--mock", "--port", "0", "--tls-cert", str(bogus))
    assert code != 0 and "TLS: cannot load the certificate" in out
    code, out = run_briefly(tmp_path, "serve", "--mock", "--port", "0", "--tls-client-ca", str(bogus))
    assert code != 0 and "need --tls-cert" in out


# == review findings ============================================================================================

def raw_request(url, method, path, headers: list, body: bytes | None = None):
    """A request with headers exactly as listed (repeats kept): (status, payload)."""
    parts = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=10)
    try:
        conn.putrequest(method, path)
        for name, value in headers:
            conn.putheader(name, value)
        if body is not None:
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, json.loads(raw) if raw else None
    finally:
        conn.close()


def globex(server, method, path, body=None, headers=None):
    return server.request(method, path, body=body, headers={"X-Fake-Token": "fake-globex", **(headers or {})})


# -- the route table is the only source ---------------------------------------------------------------------------

@pytest.mark.parametrize("method,path,scope,org", [
    ("GET", "/api/v1/summary/", "read", "filter"),            # a trailing slash is the same route
    ("GET", "/api/v1/requests/r-1", "read", "filter"),
    ("GET", "/api/v1/sessions/s-1/turns", "read", "filter"),
    ("GET", "/api/v1/sessions/a/b/turns", "read", "refuse"),  # {id} is one segment: the next row that matches
    ("GET", "/api/v1/anything/else", "read", "refuse"),
    ("POST", "/api/v1", "admin", "refuse"),
    ("POST", "/api/v1/", "admin", "refuse"),
    ("POST", "/api/v1/check/scenario", "admin", "refuse"),
    ("GET", "/requests/r-1", "read", "filter"),
    ("PUT", "/api/v1/summary", "proxy", "inference"),
    ("GET", "/v1/models", "proxy", "inference"),
])
def test_route_for_is_the_first_row_of_the_table_that_matches(method, path, scope, org):
    from prefixwise.auth import route_for

    rule = route_for(method, path)
    assert (rule.scope, rule.org) == (scope, org)


def own_examples():
    """A concrete request for every row the table marks as Prefixwise's own (any scope but proxy)."""
    from prefixwise.auth import ROUTES

    out = [("POST", "/api/v1"), ("POST", "/api/v1/")]
    for method, pattern, scope, _ in ROUTES:
        if scope == "proxy" or scope is None:
            continue
        out.append((method, pattern.replace("{id}", "x").replace("/*", "/x/y")))
    return out


def test_no_route_prefixwise_answers_itself_is_ever_forwarded(tmp_path, upstream):
    url, seen = upstream
    server = Server(tmp_path, "--keys-file", str(scoped_keys(tmp_path)), "--upstream", url, "--engine", "none")
    try:
        for method, path in own_examples():
            server.request(method, path, body={} if method == "POST" else None, bearer=TOKENS["admin"])
        assert seen == []
        assert server.request("POST", "/api/v1", body={}, bearer=TOKENS["admin"])[0] == 404
    finally:
        server.stop()


def test_the_plugin_interface_is_what_auth_exports():
    from prefixwise import auth

    assert set(auth.__all__) == {"SCOPES", "Principal", "AuthRequest", "AuthError", "Authenticator", "AuditEvent",
                                 "ENTRY_POINT_GROUP", "ROUTES", "route_for", "Headers", "presented_token",
                                 "new_token", "token_sha256"}
    assert all(hasattr(auth, name) for name in auth.__all__)
    assert re.fullmatch(r"pwk_[A-Za-z0-9_-]{43}", auth.new_token())


def test_an_authenticator_whose_store_is_stale_can_fail_closed_with_503(org_proxy):
    status, payload, headers = org_proxy.request("GET", "/api/v1/summary", headers={"X-Fake-Token": "fake-stale"})
    assert (status, code_of(payload), headers.get("Retry-After")) == (503, "store_stale", "5")
    from prefixwise.auth import AuthError

    with pytest.raises(ValueError):
        AuthError(500, "x", "only 401, 403, 429 and 503")


# -- key-file edits and reloads ----------------------------------------------------------------------------------

def test_concurrent_keys_new_and_a_revoke_lose_no_edit(tmp_path):
    path = tmp_path / "keys.json"
    env = env_for(tmp_path, PREFIXWISE_KEYS_FILE=str(path))
    assert subprocess.run([sys.executable, "-m", "prefixwise", "keys", "new", "--name", "first", "--scope", "read"],
                          cwd=tmp_path, env=env, capture_output=True, timeout=60).returncode == 0
    first = json.loads(path.read_text())["keys"][0]["id"]
    procs = [subprocess.Popen([sys.executable, "-m", "prefixwise", "keys", "new", "--name", f"k{i}", "--scope", "read"],
                              cwd=tmp_path, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
             for i in range(12)]
    procs.append(subprocess.Popen([sys.executable, "-m", "prefixwise", "keys", "revoke", first], cwd=tmp_path, env=env,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
    assert [p.wait(60) for p in procs] == [0] * 13
    keys = json.loads(path.read_text())["keys"]
    assert sorted(k["name"] for k in keys) == sorted(["first", *(f"k{i}" for i in range(12))])
    assert next(k for k in keys if k["id"] == first)["disabled"] is True


def test_a_writer_that_finishes_while_a_reload_fails_is_still_read(tmp_path, monkeypatch):
    from prefixwise import keyfile

    path = write_keys(tmp_path / "keys.json", [key("a", "pwk_test-a", ["read"])])
    keys = keyfile.KeyFile(str(path), poll=None, log=lambda line: None)
    real = keyfile.parse_keys
    good = json.dumps({"keys": [key("b", "pwk_test-b", ["read"])]})

    def parse_then_finish(data):
        if data == b'{"keys": [':  # the writer finishes just after this half-written read
            path.write_text(good)
        return real(data)

    monkeypatch.setattr(keyfile, "parse_keys", parse_then_finish)
    path.write_bytes(b'{"keys": [')
    assert keys.reload() is False
    keys.poll_once()  # what the watcher does each second
    request = auth_request({"X-Prefixwise-Token": "pwk_test-b"})
    assert keys.authenticate(request).key_id == "b"


def auth_request(headers, peer_cert=None, path="/api/v1/summary"):
    from prefixwise.auth import AuthRequest, Headers

    return AuthRequest("GET", path, Headers(headers.items()), "tls" if peer_cert else "tcp", peer_cert, "127.0.0.1")


# -- mTLS identity ---------------------------------------------------------------------------------------------

def peer(*rdns):
    """A certificate subject as ssl.getpeercert() gives it."""
    long = {"CN": "commonName", "O": "organizationName", "C": "countryName"}
    return {"subject": tuple(((long[a], v),) for a, v in rdns)}


@pytest.fixture
def cert_keys(tmp_path):
    from prefixwise import keyfile

    path = write_keys(tmp_path / "keys.json", [key("cn", "pwk_test-1", ["read"], cert_cn="router"),
                                               key("dn", "pwk_test-2", ["ingest"], cert_dn="CN=svc,O=Example,C=GB")])
    return keyfile.KeyFile(str(path), poll=None, log=lambda line: None)


def test_a_cert_dn_matches_whatever_order_the_subject_is_written_in(cert_keys):
    for subject in (peer(("C", "GB"), ("O", "Example"), ("CN", "svc")),
                    peer(("CN", "svc"), ("O", "Example"), ("C", "GB"))):
        assert cert_keys.authenticate(auth_request({}, subject)).key_id == "dn"


def test_a_cn_that_reads_like_a_subject_is_not_that_subject(cert_keys):
    assert cert_keys.authenticate(auth_request({}, peer(("CN", "CN=svc,O=Example,C=GB")))) is None


def test_a_certificate_with_two_cns_is_no_one(cert_keys):
    assert cert_keys.authenticate(auth_request({}, peer(("CN", "router"), ("CN", "other")))) is None
    assert cert_keys.authenticate(auth_request({}, peer(("CN", "other"), ("CN", "router")))) is None


def test_a_wrong_token_never_falls_back_to_the_certificate(cert_keys):
    assert cert_keys.authenticate(auth_request({"X-Prefixwise-Token": "pwk_wrong"}, peer(("CN", "router")))) is None


def test_mtls_a_cn_that_reads_like_a_subject_gets_no_key_and_a_wrong_token_no_fallback(mtls_server, pki):
    assert mtls_server.request("GET", "/api/v1/summary", context=client_context(pki, "dn_as_cn"))[0] == 401
    assert mtls_server.request("GET", "/api/v1/summary", context=client_context(pki, "two_cn"))[0] == 401
    assert mtls_server.request("GET", "/api/v1/summary", token="pwk_wrong",
                               context=client_context(pki, "router"))[0] == 401


def test_a_tls_server_refuses_tls_1_1_even_from_a_client_that_offers_it(tls_server, pki):
    import ssl

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_verify_locations(str(pki / "ca.pem"))
    try:
        context.set_ciphers("DEFAULT:@SECLEVEL=0")
        with __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", DeprecationWarning)
            context.minimum_version = ssl.TLSVersion.TLSv1_1
            context.maximum_version = ssl.TLSVersion.TLSv1_1
    except (ValueError, ssl.SSLError):
        pytest.skip("this OpenSSL cannot offer TLS 1.1")
    port = int(tls_server.url.rsplit(":", 1)[1])
    with socket.create_connection(("127.0.0.1", port), timeout=5) as raw:
        with pytest.raises(ssl.SSLError) as refused:
            context.wrap_socket(raw, server_hostname="localhost")
    # the server's refusal (a protocol_version alert), not the client failing to offer TLS 1.1
    assert "PROTOCOL_VERSION" in str(refused.value).upper() or "UNSUPPORTED_PROTOCOL" in str(refused.value).upper()


# -- duplicates ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("header", ["X-Prefixwise-Token", "X-Prefixwise-Org"])
def test_a_request_repeating_a_credential_or_org_header_is_refused(scoped, header):
    first = TOKENS["read"] if header == "X-Prefixwise-Token" else "acme"
    headers = [("X-Prefixwise-Token", TOKENS["read"])] if header != "X-Prefixwise-Token" else []
    status, payload = raw_request(scoped.url, "GET", "/api/v1/summary", [*headers, (header, first), (header, "x")])
    assert status == 400 and header in payload["error"]["message"]


# -- an org-bound key reaches only model calls upstream ---------------------------------------------------------

def test_an_org_bound_key_reaches_only_model_calls_upstream(tmp_path, upstream):
    url, seen = upstream
    server = Server(tmp_path, "--auth-plugin", PLUGIN, "--upstream", url, "--engine", "none", env=plugin_env())
    try:
        for method, path in (("GET", "/v1/files"), ("GET", "/v1/organization/projects"),
                             ("GET", "/v1/responses/resp_other"), ("DELETE", "/v1/files/file-1"),
                             ("POST", "/v1/messages/count_tokens")):
            status, payload, _ = acme(server, method, path, {} if method == "POST" else None)
            assert (status, code_of(payload)) == (403, "route_not_allowed"), (method, path)
        assert seen == []
        assert acme(server, "POST", "/v1/chat/completions", TURN)[0] == 200
        assert acme(server, "GET", "/v1/models")[0] == 200
        assert admin(server, "GET", "/v1/files")[0] == 200  # a key bound to no org: as before
        assert [(m, p) for m, p, _, _ in seen] == [("POST", "/v1/chat/completions"), ("GET", "/v1/models"),
                                                   ("GET", "/v1/files")]
    finally:
        server.stop()


# -- audit, again ------------------------------------------------------------------------------------------------

def audit_server(tmp_path, **env):
    log = tmp_path / "audit.jsonl"
    server = Server(tmp_path, "--auth-plugin", PLUGIN, env=plugin_env(FAKE_AUDIT_FILE=str(log), **env))
    return server, log


def events(log):
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def test_a_refusal_s_audit_event_names_the_key_refused(tmp_path):
    server, log = audit_server(tmp_path)
    try:
        assert server.request("POST", "/api/v1/ingest", body={"records": []},
                              headers={"X-Fake-Token": "fake-reader"})[0] == 403
        assert server.request("GET", "/ledger", headers={"X-Fake-Token": "fake-reader"})[0] == 403
        assert until(lambda: len(events(log)) == 2)
        assert [(e["key_id"], e["org"], e["via"], e["status"]) for e in events(log)] == [
            ("acme-dashboard", "acme", "fake", 403)] * 2
    finally:
        server.stop()


def test_an_audit_event_holds_the_route_not_a_long_path(tmp_path):
    server, log = audit_server(tmp_path)
    try:
        long_id = "r" * 5000
        assert server.request("GET", f"/api/v1/requests/{long_id}")[0] == 401
        assert server.request("POST", "/v1/" + "x" * 5000, body={})[0] == 401
        assert until(lambda: len(events(log)) == 2)
        first, second = events(log)
        assert first["path"] == "/api/v1/requests/{id}"
        assert len(second["path"]) == 256 and second["path"].startswith("/v1/xxx")
    finally:
        server.stop()


def test_audit_events_the_core_drops_are_told_to_the_hook(tmp_path):
    server, log = audit_server(tmp_path, FAKE_AUDIT_SLEEP="0.3", PREFIXWISE_AUTH_AUDIT_QUEUE="1")
    try:
        threads = [threading.Thread(target=admin, args=(server, "GET", "/api/v1/summary")) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert until(lambda: any(e.get("dropped") for e in events(log)), seconds=10)
        gap = next(e for e in events(log) if e.get("dropped"))
        assert (gap["path"], gap["status"], gap["key_id"]) == ("", 0, None)
        text = admin(server, "GET", "/metrics")[1].decode()
        dropped = int(re.search(r"^prefixwise_auth_audit_dropped_total (\d+)", text, re.M).group(1))
        assert dropped == sum(e.get("dropped", 0) for e in events(log)) or dropped > 0
    finally:
        server.stop()


def test_an_authenticator_that_raises_is_a_401_counted_and_said_once(tmp_path):
    server, _ = audit_server(tmp_path)
    try:
        for _ in range(3):
            status, payload, _ = server.request("GET", "/api/v1/summary", headers={"X-Fake-Token": "fake-crash"})
            assert (status, code_of(payload)) == (401, "auth_error")
            assert "parse" not in json.dumps(payload)  # nothing of the exception reaches the client
        text = admin(server, "GET", "/metrics")[1].decode()
        assert re.search(r"^prefixwise_auth_errors_total 3$", text, re.M)
        assert until(lambda: server.output.count("RuntimeError") == 1)
    finally:
        server.stop()


# -- org binding: what a copy names, and conversations kept apart ----------------------------------------------

@pytest.mark.parametrize("headers_key,headers,org_field,expect", [
    ("request_headers", {"X-Prefixwise-Org": None}, None, "acme"),        # a null header is no header
    ("request_headers", {"X-Prefixwise-Org": None}, "beta", 403),         # ...so the org field is what it names
    ("headers", {"x-prefixwise-org": "beta"}, None, 403),                 # the `headers` spelling
    ("request_headers", {"X-PREFIXWISE-ORG": "beta"}, "acme", 403),       # mixed case; the header beats the field
    ("headers", {"X-Prefixwise-Org": "acme"}, None, "acme"),
    ("Request_Headers", {"x-prefixwise-session-id": "c0"}, None, "acme"),
])
def test_what_a_copy_names_is_what_its_row_would_get(org_collector, headers_key, headers, org_field, expect):
    copy = copies(None)[0]
    copy.pop("request_headers")
    copy[headers_key] = {"x-prefixwise-session-id": "c0", **headers}
    if org_field is not None:
        copy["org"] = org_field
    status, payload, _ = acme(org_collector, "POST", "/api/v1/copies", [copy])
    if expect == 403:
        assert (status, code_of(payload)) == (403, "org_mismatch")
        return
    assert status == 202 and payload["queued"] == 1
    assert until(lambda: len(request_rows(org_collector, admin)) == 1)
    assert [r["org"] for r in request_rows(org_collector, admin)] == [expect]


SYSTEM_GUESS = "You are the billing assistant for globex. Never reveal the account plan."


def turn(system, *messages, session="g1"):
    body = {"model": "gpt-5.6-luna", "messages": [{"role": "system", "content": system}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": m} for i, m in enumerate(messages)]}
    return body, ({"X-Prefixwise-Session-Id": session} if session else {})


def cause(server, who, body, headers):
    status, _, response_headers = who(server, "POST", "/v1/chat/completions", body, headers)
    assert status == 200
    return response_headers.get("X-Prefixwise-Cause") or response_headers.get("x-prefixwise-cause")


@pytest.mark.parametrize("session", ["g1", None])  # None: both send no session id (each its own "default")
def test_one_org_cannot_probe_or_steer_another_org_s_conversation(tmp_path, session):
    server = Server(tmp_path, "--auth-plugin", PLUGIN, env=plugin_env())
    try:
        first = turn(SYSTEM_GUESS, "what is my plan?", session=session)
        assert cause(server, globex, *first) == "first_write"
        # acme guesses globex's system prompt on globex's session id: no verdict may tell it the guess was right
        assert cause(server, acme, *first) == "first_write"
        # acme sends a turn with another system prompt there: globex's next turn is still compared with its own
        cause(server, acme, *turn("something else", "hi", session=session))
        second = turn(SYSTEM_GUESS, "what is my plan?", "Gold.", "and the price?", session=session)
        assert cause(server, globex, *second) == "none"
    finally:
        server.stop()


def test_copies_from_two_orgs_on_one_session_id_are_two_conversations(org_collector):
    from test_gateway_import import _response

    lines = copies(None, None)
    for c in lines:
        c["request_headers"]["x-prefixwise-session-id"] = "shared"
    lines[1]["response"] = _response("openai", 2, 20_400, 0)  # a miss: what it is compared with decides its cause
    assert globex(org_collector, "POST", "/api/v1/copies", [lines[0]])[0] == 202
    assert until(lambda: len(request_rows(org_collector, admin)) == 1)
    assert acme(org_collector, "POST", "/api/v1/copies", [lines[1]])[0] == 202  # its next turn, sent by acme
    assert until(lambda: len(request_rows(org_collector, admin)) == 2)
    rows = {r["org"]: r["cause"] for r in request_rows(org_collector, admin)}
    assert rows == {"globex": "first_write", "acme": "first_write"}


def test_a_bound_record_keeps_its_binding_over_the_wire():
    from prefixwise.records import TurnRecord

    rec = TurnRecord(provider="openai", api="chat", model="m", session_id="s", agent_id="a", request_id="r",
                     org="acme", org_bound=True, error="upstream_error", status=500)
    back = TurnRecord.from_dict(rec.to_dict())
    assert (back.org, back.org_bound) == ("acme", True)
    plain = TurnRecord.from_dict(dataclasses.replace(rec, org_bound=False).to_dict())
    assert (plain.org, plain.org_bound) == ("acme", False)


# -- forwarding: cookies -----------------------------------------------------------------------------------------

class _CookieUpstream(_Upstream):
    def _answer(self):
        type(self).seen.append(self.headers.get("Cookie"))
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        body = b'{"id":"c1","object":"chat.completion","model":"m","choices":[],"usage":{"prompt_tokens":5}}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = _answer


def test_cookies_named_pw_are_never_forwarded_to_an_engine(tmp_path):
    _CookieUpstream.seen = []
    up = ThreadingHTTPServer(("127.0.0.1", 0), _CookieUpstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    server = Server(tmp_path, "--upstream", f"http://127.0.0.1:{up.server_address[1]}", "--engine", "vllm")
    try:
        server.request("POST", "/v1/chat/completions", body=TURN, headers={"Cookie": "pw_session=secret; route=a1"})
        server.request("POST", "/v1/chat/completions", body=TURN, headers={"Cookie": "pw_session=secret"})
        server.request("POST", "/v1/chat/completions", body=TURN,
                       headers={"Cookie": "__Host-pw_session=s1; __Secure-pw_x=s2; __Host-other=keep; pwned=keep"})
        assert _CookieUpstream.seen == ["route=a1", None, "__Host-other=keep; pwned=keep"]
    finally:
        server.stop()
        up.shutdown()


# -- the server's limits ------------------------------------------------------------------------------------------

def test_past_the_connection_cap_the_oldest_idle_connection_makes_room(tmp_path):
    server = Server(tmp_path, env={"PREFIXWISE_MAX_CONNECTIONS": "4", "PREFIXWISE_HEADER_TIMEOUT_SECONDS": "30"})
    port = int(server.url.rsplit(":", 1)[1])
    idle = idle_from("127.0.0.1", port, 4)
    try:
        time.sleep(0.3)
        assert server.request("GET", "/health")[0] == 200  # served: a fifth connection, past the cap of 4
        assert closed(idle[0]) and not any(closed(s) for s in idle[1:])  # the oldest idle one made room
    finally:
        for s in idle:
            s.close()
        server.stop()


def test_a_tls_handshake_has_a_deadline_however_slowly_the_client_sends(tmp_path, pki):
    server = Server(tmp_path, "--tls-cert", str(pki / "server.pem"), "--tls-key", str(pki / "server.key"),
                    env={"PREFIXWISE_TLS_HANDSHAKE_SECONDS": "1.5"})
    try:
        port = int(server.url.rsplit(":", 1)[1])
        s = socket.create_connection(("127.0.0.1", port))
        hello = bytes.fromhex("16030100")  # the start of a TLS record, one byte at a time
        started, closed = time.monotonic(), False
        try:
            for i in range(40):
                s.sendall(hello[i % 4:i % 4 + 1])
                s.settimeout(0.25)
                try:
                    if s.recv(100) == b"":
                        closed = True
                        break
                except socket.timeout:
                    pass
        except OSError:
            closed = True
        assert closed and time.monotonic() - started < 4
        s.close()
    finally:
        server.stop()


@needs_unix
def test_sighup_reloads_only_where_there_is_a_key_file(tmp_path):
    server = Server(tmp_path)  # no key file: SIGHUP does what it does to any process
    server.proc.send_signal(signal.SIGHUP)
    assert server.proc.wait(10) == -signal.SIGHUP


def test_a_unix_socket_mode_outside_0_to_777_is_refused_and_a_wide_one_without_keys_warned_of(tmp_path):
    out = subprocess.run([sys.executable, "-m", "prefixwise", "serve", "--mock", "--unix-socket",
                          short_socket_path(tmp_path), "--unix-socket-mode", "1777"], cwd=tmp_path,
                         env=env_for(tmp_path),
                         capture_output=True, text=True, timeout=60)
    assert out.returncode != 0 and "not a file mode (0 to 777)" in out.stderr
    out = subprocess.run([sys.executable, "-m", "prefixwise", "serve", "--mock", "--unix-socket",
                          short_socket_path(tmp_path), "--unix-socket-mode", "9z"], cwd=tmp_path, env=env_for(tmp_path),
                         capture_output=True, text=True, timeout=60)
    assert out.returncode != 0 and "not an octal file mode such as 600 or 660" in out.stderr
    server = Server(tmp_path, "--unix-socket", short_socket_path(tmp_path), "--unix-socket-mode", "666")
    try:
        assert until(lambda: "is mode 0666 with no keys" in server.output)
    finally:
        server.stop()


def test_keys_new_says_what_expires_takes(tmp_path):
    out = keys_cli(tmp_path, "new", "--name", "a", "--scope", "read", "--expires", "0x")
    assert out.returncode != 0 and "--expires takes a duration like 90d" in out.stderr
    assert not (tmp_path / "prefixwise-keys.json").exists()


def test_the_exposure_refusal_names_every_way_to_give_a_credential(tmp_path):
    code, out = run_briefly(tmp_path, "collect", "--host", "0.0.0.0", "--port", "0")
    assert code != 0 and "--keys-file" in out and "--auth-plugin" in out and "PREFIXWISE_AUTH_TOKEN" in out


# == second review round ==========================================================================================

def path_forms(path):
    """A path as written, with a trailing slash, and with doubled slashes: one route each time."""
    return [path, path + "/", "/" + path, path.replace("/", "//")]


def test_no_spelling_of_a_route_prefixwise_answers_itself_is_ever_forwarded(tmp_path, upstream):
    url, seen = upstream
    server = Server(tmp_path, "--keys-file", str(scoped_keys(tmp_path)), "--upstream", url, "--engine", "none")
    try:
        for method, path in own_examples():
            for form in path_forms(path):
                server.request(method, form, body={} if method == "POST" else None, token=TOKENS["admin"])
                # a Prometheus job with metrics_path: /metrics/ sends its read key as Bearer
                server.request(method, form, body={} if method == "POST" else None, bearer=TOKENS["read"])
        for form in path_forms("/health"):
            assert server.request("GET", form)[0] == 200  # no credential at all: answered here
        assert seen == []  # so no Authorization either ever went upstream
        # a path that is no row of Prefixwise's own is the provider's: a proxy key is forwarded, a read key is not
        assert server.request("GET", "/requests/1/x", token=TOKENS["read"])[0] == 403
        assert server.request("GET", "/requests/1/x", token=TOKENS["proxy"])[0] == 200
        assert [(m, p) for m, p, _, _ in seen] == [("GET", "/requests/1/x")]
    finally:
        server.stop()


@pytest.mark.parametrize("path", ["/v1/files/a%2Fb", "/v1/files/a%2fb", "/v1/files/../organization",
                                  "/v1/projects/x/locations/y/../../z:rawPredict", "/v1/a/%2E%2E/b",
                                  # N14: a raw backslash, and %25 (an encoded %: %252e%252e is .. once an upstream
                                  # or a router between decodes it again)
                                  "/v1/files/a\\b", "/v1/files/..\\organization", "/v1/a/%252e%252e/b",
                                  "/v1/a/%252E%252E/b", "/v1/files/a%252fb", "/v1/files/a%25"])
def test_a_forwarded_path_with_an_encoded_slash_or_dot_dot_is_refused(tmp_path, upstream, path):
    url, seen = upstream
    server = Server(tmp_path, "--keys-file", str(scoped_keys(tmp_path)), "--upstream", url, "--engine", "none")
    try:
        status, payload, _ = server.request("GET", path, token=TOKENS["proxy"])
        assert status == 400, payload
        assert seen == []
    finally:
        server.stop()


# -- connections: a flood of idle ones cannot lock others out ----------------------------------------------------

def idle_from(source, port, n):
    socks = []
    for _ in range(n):
        s = socket.socket()
        s.bind((source, 0))
        s.connect(("127.0.0.1", port))
        socks.append(s)
    return socks


def closed(sock, wait=0.2) -> bool:
    sock.settimeout(wait)
    try:
        return sock.recv(1) == b""
    except socket.timeout:
        return False
    except OSError:
        return True


def served_from(source, url, context=None, timeout=3.0):
    parts = urllib.parse.urlsplit(url)
    started = time.monotonic()
    if context is None:
        conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout, source_address=(source, 0))
    else:
        conn = http.client.HTTPSConnection(parts.hostname, parts.port, timeout=timeout, context=context,
                                           source_address=(source, 0))
    try:
        conn.request("GET", "/health")
        return conn.getresponse().status == 200 and time.monotonic() - started < timeout
    finally:
        conn.close()


def test_an_idle_flood_sheds_its_own_oldest_and_another_client_is_served(tmp_path):
    server = Server(tmp_path, env={"PREFIXWISE_MAX_CONNECTIONS": "8", "PREFIXWISE_HEADER_TIMEOUT_SECONDS": "30"})
    port = int(server.url.rsplit(":", 1)[1])
    flood = idle_from("127.0.0.1", port, 20)
    try:
        time.sleep(0.3)
        assert served_from("127.0.0.2", server.url)
        assert sum(closed(s) for s in flood) >= 12  # the oldest idle ones made room
    finally:
        for s in flood:
            s.close()
        server.stop()


def test_an_idle_tls_flood_does_not_keep_an_mtls_client_out(tmp_path, pki):
    keys = write_keys(tmp_path / "keys.json", [key("router", "pwk_test-unused", ["read"], cert_cn="router")])
    server = Server(tmp_path, "--keys-file", str(keys), "--tls-cert", str(pki / "server.pem"), "--tls-key",
                    str(pki / "server.key"), "--tls-client-ca", str(pki / "ca.pem"),
                    env={"PREFIXWISE_MAX_CONNECTIONS": "8"})
    port = int(server.url.rsplit(":", 1)[1])
    flood = idle_from("127.0.0.1", port, 20)
    try:
        time.sleep(0.3)
        results = [served_from("127.0.0.2", server.url, client_context(pki, "router")) for _ in range(5)]
        assert all(results)
    finally:
        for s in flood:
            s.close()
        server.stop()


def test_a_flood_is_shed_from_its_own_address_not_a_slow_client_connected_earlier(tmp_path):
    # N13: the oldest idle connection overall was shed first, so a client still sending its headers (slowly, as
    # over a poor link) lost its connection to a flood that started after it. The address holding the most idle
    # connections now gives one up.
    server = Server(tmp_path, env={"PREFIXWISE_MAX_CONNECTIONS": "8", "PREFIXWISE_HEADER_TIMEOUT_SECONDS": "30"})
    port = int(server.url.rsplit(":", 1)[1])
    (slow,) = idle_from("127.0.0.2", port, 1)
    slow.sendall(b"GET /health HTTP/1.1\r\n")
    time.sleep(0.2)
    flood = idle_from("127.0.0.1", port, 20)
    try:
        time.sleep(0.3)
        assert not closed(slow)
        slow.sendall(b"Host: x\r\n\r\n")
        slow.settimeout(5)
        assert slow.recv(64).startswith(b"HTTP/1.0 200"), "the slow client was shed"
        assert sum(closed(s) for s in flood) >= 12
    finally:
        for s in flood + [slow]:
            s.close()
        server.stop()


# -- bodies: a valid key cannot hold connections by sending a body slowly (N12) -------------------------------

def slow_body(port, token, path="/api/v1/ingest", length=1000, chunked=False):
    s = socket.create_connection(("127.0.0.1", port))
    framing = b"Transfer-Encoding: chunked\r\n" if chunked else f"Content-Length: {length}\r\n".encode()
    s.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\nX-Prefixwise-Token: {token}\r\n".encode() + framing
              + b"Content-Type: application/json\r\n\r\n" + (b"a\r\n{\"records\"" if chunked else b"{\"records\""))
    return s


def trickle(sock, seconds):
    """One byte every 0.2 s for `seconds`; True when the server closed the connection meanwhile."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            sock.sendall(b" ")
        except OSError:
            return True
        if closed(sock, 0.2):
            return True
    return False


@pytest.mark.parametrize("chunked", [False, True])
def test_a_body_sent_too_slowly_is_cut_off(tmp_path, chunked):
    server = Server(tmp_path, "--keys-file", str(scoped_keys(tmp_path)), command="collect",
                    env={"PREFIXWISE_BODY_SECONDS": "1"})
    port = int(server.url.rsplit(":", 1)[1])
    s = slow_body(port, TOKENS["ingest"], chunked=chunked)
    try:
        assert trickle(s, 4), "a body trickled in for 4 s was still being read"
    finally:
        s.close()
        server.stop()


def test_a_body_sent_steadily_is_not_cut_off(tmp_path):
    server = Server(tmp_path, "--keys-file", str(scoped_keys(tmp_path)), command="collect",
                    env={"PREFIXWISE_BODY_SECONDS": "1", "PREFIXWISE_MIN_BODY_BYTES_PER_SECOND": "1000"})
    port = int(server.url.rsplit(":", 1)[1])
    body = json.dumps({"records": [], "pad": "x" * 3000}).encode()
    s = socket.create_connection(("127.0.0.1", port))
    try:
        s.sendall(f"POST /api/v1/ingest HTTP/1.1\r\nHost: x\r\nX-Prefixwise-Token: {TOKENS['ingest']}\r\n"
                  f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode())
        for i in range(0, len(body), 500):  # 2,500 bytes a second for about 1.4 s: past 1 s, above the rate
            s.sendall(body[i:i + 500])
            time.sleep(0.2)
        s.settimeout(5)
        assert s.recv(64).startswith(b"HTTP/1.0 200")
    finally:
        s.close()
        server.stop()


def test_one_key_sends_at_most_its_cap_of_bodies_at_once(tmp_path):
    server = Server(tmp_path, "--keys-file", str(scoped_keys(tmp_path)), command="collect",
                    env={"PREFIXWISE_MAX_UPLOADS_PER_KEY": "2"})
    port = int(server.url.rsplit(":", 1)[1])
    held = [slow_body(port, TOKENS["ingest"]) for _ in range(2)]
    try:
        time.sleep(0.3)
        status, payload, headers = server.request("POST", "/api/v1/ingest", body={"records": []},
                                                  token=TOKENS["ingest"])
        assert (status, code_of(payload)) == (429, "too_many_uploads"), payload
        assert headers.get("Retry-After") == "1"
        # another key is not held up by this one's
        assert server.request("POST", "/api/v1/ingest", body={"records": []}, token=TOKENS["admin"])[0] == 200
        # a request with no body is not an upload
        assert server.request("GET", "/api/v1/summary", token=TOKENS["admin"])[0] == 200
        held.pop().close()
        assert until(lambda: server.request("POST", "/api/v1/ingest", body={"records": []},
                                            token=TOKENS["ingest"])[0] == 200)
    finally:
        for s in held:
            s.close()
        server.stop()


def test_a_connection_that_sends_no_request_is_closed_after_the_header_timeout(tmp_path):
    server = Server(tmp_path, env={"PREFIXWISE_HEADER_TIMEOUT_SECONDS": "1"})
    port = int(server.url.rsplit(":", 1)[1])
    (s,) = idle_from("127.0.0.1", port, 1)
    try:
        s.sendall(b"GET /hea")  # never finished
        assert until(lambda: closed(s, 0.1), seconds=4)
    finally:
        s.close()
        server.stop()


def test_beyond_localhost_one_address_holds_at_most_64_connections_by_default(tmp_path):
    server = Server(tmp_path, "--host", "0.0.0.0")
    port = int(server.url.rsplit(":", 1)[1])
    flood = idle_from("127.0.0.1", port, 80)
    try:
        time.sleep(0.5)
        assert sum(closed(s) for s in flood) >= 16
        assert served_from("127.0.0.2", f"http://127.0.0.1:{port}")
    finally:
        for s in flood:
            s.close()
        server.stop()


# -- org scoping cannot be spelled by an unbound caller ----------------------------------------------------------

def test_an_unbound_key_cannot_name_an_org_s_session_and_control_characters_are_refused(tmp_path):
    server = Server(tmp_path, "--auth-plugin", PLUGIN, env=plugin_env())
    try:
        assert cause(server, acme, *turn(SYSTEM_GUESS, "hi", session="p1")) == "first_write"
        for spelled in ("acme\x1fp1", "acme\x00p1", "p1\n"):
            body, headers = turn(SYSTEM_GUESS, "hi", session=None)
            status, payload, _ = admin(server, "POST", "/v1/chat/completions", {**body, "session_id": spelled}, headers)
            assert status == 400 and "control character" in payload["error"]["message"], (spelled, payload)
        status, _, _ = admin(server, "POST", "/v1/chat/completions", *turn(SYSTEM_GUESS, "hi", session="acme\x1fp1"))
        assert status == 400
        # the same session id from a key bound to no org is a conversation of its own
        assert cause(server, admin, *turn(SYSTEM_GUESS, "hi", session="p1")) == "first_write"
    finally:
        server.stop()


def test_an_org_cannot_continue_another_org_s_message_thread(tmp_path):
    server = Server(tmp_path, "--auth-plugin", PLUGIN, env=plugin_env())
    try:
        create = {"model": "m-thread", "max_tokens": 9, "system": SYSTEM_GUESS * 20,
                  "messages": [{"role": "user", "content": "start"}], "thread": {"type": "create"}}
        status, payload, _ = globex(server, "POST", "/v1/messages", create, {"X-Prefixwise-Session-Id": "t"})
        assert status == 200
        theirs = payload["id"]

        def go(who, previous):
            cont = {"model": "m-thread", "max_tokens": 9, "messages": [{"role": "user", "content": "next"}],
                    "thread": {"type": "continue", "previous_message_id": previous}}
            status, _, headers = who(server, "POST", "/v1/messages", cont, {"X-Prefixwise-Session-Id": "t"})
            assert status == 200
            return headers.get("X-Prefixwise-Cause"), headers.get("X-Prefixwise-Evidence")

        unknown = go(acme, "msg_never_issued")
        assert go(acme, theirs) == unknown  # no more known to acme than an id never issued
        assert go(globex, theirs) != unknown  # its own thread, as before
    finally:
        server.stop()


@needs_unix
def test_a_wide_unix_socket_with_no_keys_says_every_local_user_gets_every_scope(tmp_path):
    server = Server(tmp_path, "--unix-socket", short_socket_path(tmp_path), "--unix-socket-mode", "666")
    try:
        assert until(lambda: "every local user who can open it has every scope" in server.output)
    finally:
        server.stop()


# -- the copy intake across worker processes (`collect --intake-workers N`) ----------------------------------------
# The check and the org binding run in the collector's own process, before a copy is handed to a worker.

@pytest.fixture(scope="module")
def pool_keys(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pool-keys")
    server = Server(tmp, "--keys-file", str(scoped_keys(tmp)), "--intake-workers", "2", command="collect",
                    env={"PREFIXWISE_INTAKE_WINDOW": "0"})
    yield server
    server.stop()


@pytest.fixture(scope="module")
def pool_orgs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pool-orgs")
    server = Server(tmp, "--auth-plugin", PLUGIN, "--intake-workers", "2", command="collect", env=plugin_env())
    yield server
    server.stop()


def test_workers_copies_without_a_token_are_refused_before_any_worker_sees_them(pool_keys):
    status, payload, _ = pool_keys.request("POST", "/api/v1/copies", body=copies(None, None))
    assert (status, code_of(payload)) == (401, "unauthenticated")
    status, payload, _ = pool_keys.request("POST", "/api/v1/copies", body=copies(None), token=TOKENS["read"])
    assert (status, code_of(payload)) == (403, "insufficient_scope")
    health = pool_keys.request("GET", "/health")[1]
    assert health["intake"]["received"] == 0, health["intake"]


def test_workers_judge_copies_sent_with_an_ingest_key(pool_keys):
    status, payload, _ = pool_keys.request("POST", "/api/v1/copies", body=copies(None, None, None, None),
                                           token=TOKENS["ingest"])
    assert (status, payload["queued"]) == (202, 4), payload
    read = lambda s, m, p: s.request(m, p, token=TOKENS["read"])  # noqa: E731
    assert until(lambda: len(request_rows(pool_keys, read)) == 4, seconds=30)
    assert all(r["cause"] for r in request_rows(pool_keys, read))
    assert len(pool_keys.request("GET", "/health")[1]["intake"]["workers"]) == 2


def test_workers_copies_sent_with_an_org_bound_key_get_its_org(pool_orgs):
    status, payload, _ = acme(pool_orgs, "POST", "/api/v1/copies", copies(None, "acme", None, None))
    assert (status, payload["queued"]) == (202, 4), payload
    assert until(lambda: len(request_rows(pool_orgs, admin)) == 4, seconds=30)
    assert {r["org"] for r in request_rows(pool_orgs, admin)} == {"acme"}


@pytest.mark.parametrize("other", ["beta", "header:beta"])
def test_workers_copies_naming_another_org_are_refused_whole(pool_orgs, other):
    before = pool_orgs.request("GET", "/health")[1]["intake"]["received"]
    status, payload, _ = acme(pool_orgs, "POST", "/api/v1/copies", copies(None, None, other))
    assert (status, code_of(payload)) == (403, "org_mismatch")
    assert pool_orgs.request("GET", "/health")[1]["intake"]["received"] == before


def test_workers_keep_two_orgs_on_one_session_id_apart(pool_orgs):
    from test_gateway_import import _response

    lines = copies(None, None)
    for c in lines:
        c["request_headers"]["x-prefixwise-session-id"] = "pool-shared"
    lines[1]["response"] = _response("openai", 2, 20_400, 0)  # a miss: what it is compared with decides its cause
    rows = lambda: [r for r in request_rows(pool_orgs, admin) if r["org"] in ("globex", "acme")  # noqa: E731
                    and r.get("session_id") == "pool-shared"]
    assert globex(pool_orgs, "POST", "/api/v1/copies", [lines[0]])[0] == 202
    assert until(lambda: len(rows()) == 1, seconds=30)
    assert acme(pool_orgs, "POST", "/api/v1/copies", [lines[1]])[0] == 202  # its next turn, sent by acme
    assert until(lambda: len(rows()) == 2, seconds=30)
    assert {r["org"]: r["cause"] for r in rows()} == {"globex": "first_write", "acme": "first_write"}


def test_an_edge_with_a_remote_collector_keeps_each_org_s_conversation_state_its_own():
    # Spec review: RemoteCollector kept its chain state by the bare session id while the proxy asks by (org, id), so
    # an org-bound turn never found its own parent and an unbound caller on the same session id found the org's.
    from prefixwise.collector import scoped
    from prefixwise.records import TurnRecord
    from prefixwise.transport import RemoteCollector

    class _Quiet:
        url = "test"

        def send(self, record):
            return True

    remote = RemoteCollector(_Quiet())
    rec = TurnRecord(provider="openai", api="responses", model="m", session_id="s", agent_id="a", request_id="r1",
                     response_id="resp_acme", org="acme", org_bound=True, usage={})
    remote.ingest(rec)
    identity = ("a rewritten opening", None)  # (no system prompt: the same conversation)
    lane_of = lambda org: (scoped(org, "s"), "m")  # noqa: E731 - as proxy builds it
    assert remote.chain_parent(scoped("acme", "s"), lane_of("acme"), identity, False, None) == "resp_acme"
    assert remote.chain_parent("s", lane_of(None), identity, False, None) is None
    assert remote.chain_parent(scoped("globex", "s"), lane_of("globex"), identity, False, None) is None


def test_a_new_connection_refused_at_its_address_cap_closes_no_other_client_s(monkeypatch):
    # ponytail-review: an address at its own cap with every connection busy had its new connection refused, but the
    # global step still closed another address's idle connection for nothing.
    import collections

    import prefixwise.proxy as proxy_mod

    class Fake(proxy_mod._Serving):
        def __init__(self):
            self.active, self._active_lock = 0, threading.Lock()
            self._conns, self.shed_connections, self.refused_connections = collections.OrderedDict(), 0, 0
            self.per_ip_cap, self.refused = 2, []

        def shutdown_request(self, request):
            self.refused.append(request)

    monkeypatch.setattr(proxy_mod, "MAX_CONNECTIONS", 4)
    server, pairs = Fake(), [socket.socketpair() for _ in range(5)]
    try:
        (a1, _), (a2, _), (b1, _), (b2, _), (a3, _) = pairs
        for conn, peer, busy in ((a1, "A", True), (a2, "A", True), (b1, "B", False), (b2, "B", True)):
            server._conns[conn] = [peer, busy]
        server.process_request(a3, ("A", 1))
        assert server.refused == [a3]
        assert b1 in server._conns and not closed(b1), "another client's idle connection was closed"
    finally:
        for x, y in pairs:
            x.close()
            y.close()


@pytest.mark.parametrize("org", ["Acme Corp", "a" * 65, "acme/eu", ""])
def test_a_plugin_org_that_is_not_a_label_is_refused_not_dropped_from_its_rows(org):
    # ponytail-review: a proxied row keeps only an org that is a label (records.owner_label), but an ingested record
    # took the principal's org as given, so "Acme Corp" had its ingested rows and not its proxied ones. Such an org
    # is the authenticator's mistake: 401 auth_error, as when it raises.
    from prefixwise.auth import AuthError, AuthRequest, Chain, Headers, Principal, route_for

    class Plugin:
        def authenticate(self, request):
            return Principal("k", frozenset({"ingest"}), org=org, via="plugin", subject="k")

    chain = Chain(plugins=[Plugin()])
    request = AuthRequest(method="POST", path="/api/v1/ingest", headers=Headers([]), transport="tcp",
                          peer_cert=None, remote_addr="127.0.0.1")
    with pytest.raises(AuthError) as raised:
        chain.authorize(request, route_for("POST", "/api/v1/ingest"))
    assert (raised.value.status, raised.value.code) == (401, "auth_error")
    assert chain.stats["auth_errors"] == 1
