"""Auth on `prefixwise serve` and `prefixwise collect`: scoped keys, Bearer, the legacy token, TLS, Unix sockets.

Every test starts the real command (a subprocess, as a user starts it) and talks to it over a real socket. The seams:
the HTTP surface of both servers (status, error code, what reaches the upstream), `prefixwise keys`, and
`prefixwise.auth`'s public names that a plugin is written against. Tokens here are made up for the test."""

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
            "disabled": False, "cert_subject": None, **extra}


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
    ("GET", "/api/v1/prices", None, "read"),
    ("POST", "/api/v1/explain", {"previous": TURN, "current": TURN}, "read"),
    ("POST", "/api/v1/check/scenario", {"name": "x"}, "read"),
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
    """True once check() is; False after `seconds`."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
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
    ({"keys": [key("a", "t", ["read"], cert_subject="r"), key("b", "u", ["read"], cert_subject="r")]}, "another key's"),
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
    assert not (set(tmp_path.iterdir()) - {path})  # written in place by a rename: no temporary file left


def test_keys_list_shows_each_key_and_never_a_secret(tmp_path):
    first = keys_cli(tmp_path, "new", "--name", "router", "--scope", "proxy").stdout.strip()
    keys_cli(tmp_path, "new", "--name", "grafana", "--scope", "read")
    listed = keys_cli(tmp_path, "list")
    assert listed.returncode == 0
    assert "router" in listed.stdout and "grafana" in listed.stdout and "active" in listed.stdout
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

    status, payload, _ = acme(org_collector, "POST", "/api/v1/ingest", {"records": [record("r1"), record("r2", "beta")]})
    assert (status, code_of(payload)) == (403, "org_mismatch")
    assert admin(org_collector, "GET", "/api/v1/requests")[1]["requests"] == []
    status, payload, _ = acme(org_collector, "POST", "/api/v1/ingest", {"records": [record("r1"), record("r2", "acme")]})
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
    out = subprocess.run([sys.executable, "-m", "prefixwise", "serve", "--mock", "--port", "0", "--auth-plugin", plugin],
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

    def name(cn, org=None):
        attrs = ([x509.NameAttribute(NameOID.ORGANIZATION_NAME, org)] if org else []) + \
            [x509.NameAttribute(NameOID.COMMON_NAME, cn)]
        return x509.Name(attrs)

    def save(stem, key, cert):
        (folder / f"{stem}.key").write_bytes(key.private_bytes(serialization.Encoding.PEM,
                                                               serialization.PrivateFormat.PKCS8,
                                                               serialization.NoEncryption()))
        (folder / f"{stem}.pem").write_bytes(cert.public_bytes(serialization.Encoding.PEM))

    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca = (x509.CertificateBuilder().subject_name(name("test-ca")).issuer_name(name("test-ca"))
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

    for stem, (cn, org, server) in {"server": ("localhost", None, True), **clients}.items():
        key = ec.generate_private_key(ec.SECP256R1())
        builder = (x509.CertificateBuilder().subject_name(name(cn, org)).issuer_name(ca.subject)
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
    for stem, (cn, org, server) in {"server": ("localhost", None, True), **clients}.items():
        subj = (f"/O={org}" if org else "") + f"/CN={cn}"
        run("req", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes", "-keyout", f"{stem}.key",
            "-out", f"{stem}.csr", "-subj", subj)
        ext = folder / f"{stem}.ext"
        ext.write_text("subjectAltName=DNS:localhost,IP:127.0.0.1\n" if server else "basicConstraints=CA:FALSE\n")
        run("x509", "-req", "-in", f"{stem}.csr", "-CA", "ca.pem", "-CAkey", "ca.key", "-CAcreateserial",
            "-out", f"{stem}.pem", "-days", "1", "-extfile", ext.name)


CLIENTS = {"router": ("router", None, False), "full": ("router-full", "Example", False),
           "stranger": ("stranger", None, False)}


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
    keys = write_keys(tmp / "keys.json", [key("router", "pwk_test-unused-1", ["read"], cert_subject="router"),
                                          key("full", "pwk_test-unused-2", ["ingest"],
                                              cert_subject="CN=router-full,O=Example"),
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
    proc = subprocess.Popen([sys.executable, "-m", "prefixwise", *args], cwd=tmp_path, env=env_for(tmp_path, **(env or {})),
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
