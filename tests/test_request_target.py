"""The request-target names a path on the upstream, never the host it goes to.

`prefixwise serve` forwards a request to its configured upstream with the server's own provider key. The
upstream URL was the base URL with the client's request-target appended as given, and http.server takes any
request-target: one with no leading "/" (`7:PORT/x` after `http://127.0.0.1`, `.attacker.example/x` after
`https://api.openai.com`, `@host/x` after anything) named another host, and the key went there.

These tests start the real command with a fake upstream on 127.0.0.1 and a catcher on 127.0.0.17 (another
loopback address), send raw request-targets over a socket, and check that the catcher hears nothing."""
import json
import os
import re
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

KEY = "sk-test-request-target"
CATCHER_HOST = "127.0.0.17"


def _env(tmp_path, **extra):
    proxies = {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}
    env = {k: v for k, v in os.environ.items()  # nothing of the developer's own setup reaches the command
           if not k.startswith("PREFIXWISE_") and k.lower() not in proxies
           and k not in ("ANTHROPIC_BASE_URL", "OPENAI_BASE_URL")}
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env.update(PYTHONPATH=src, PYTHONUNBUFFERED="1", HOME=str(tmp_path), NO_PROXY="*",
               PREFIXWISE_API_KEY=KEY, **extra)
    return env


def _serve(tmp_path, upstream, **extra_env):
    """`prefixwise serve --upstream <upstream>`; (process, port) once its banner names the port."""
    args = [sys.executable, "-m", "prefixwise", "serve", "--port", "0", "--upstream", upstream,
            "--engine", "none", "--ledger", str(tmp_path / "ledger.db")]
    proc = subprocess.Popen(args, cwd=tmp_path, env=_env(tmp_path, **extra_env), text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    watchdog = threading.Timer(20, proc.kill)
    watchdog.start()
    seen = []
    try:
        for line in proc.stdout:
            seen.append(line)
            found = re.search(r"Prefixwise proxy on http://127\.0\.0\.1:(\d+)", line)
            if found:
                threading.Thread(target=proc.stdout.read, daemon=True).start()  # never block on a full pipe
                return proc, int(found.group(1))
    finally:
        watchdog.cancel()
    proc.kill()
    raise AssertionError("no banner from prefixwise serve:\n" + "".join(seen))


class _Recorder(BaseHTTPRequestHandler):
    """Answers every request 200 with a chat completion and records (method, path, headers)."""

    def _answer(self):
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        self.server.seen.append((self.command, self.path, {k.lower(): v for k, v in self.headers.items()}))
        data = json.dumps({"id": "c", "object": "chat.completion", "model": "gpt-4o-mini",
                           "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                                        "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = do_DELETE = do_HEAD = _answer

    def log_message(self, *args):
        pass


def _recorder(host):
    try:
        server = ThreadingHTTPServer((host, 0), _Recorder)
    except OSError as exc:  # 127.0.0.17 is loopback on Linux; not every OS routes the whole 127/8
        pytest.skip(f"cannot listen on {host}: {exc}")
    server.seen = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture(scope="module")
def catcher():
    """An HTTP server on another loopback address: what a stolen request would reach."""
    server = _recorder(CATCHER_HOST)
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def upstream():
    server = _recorder("127.0.0.1")
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def served(tmp_path_factory, upstream):
    """serve with the fake upstream (with a port) as its upstream."""
    tmp = tmp_path_factory.mktemp("served")
    proc, port = _serve(tmp, f"http://127.0.0.1:{upstream.server_address[1]}")
    yield port
    proc.kill()
    proc.wait()


@pytest.fixture(scope="module")
def served_portless(tmp_path_factory):
    """serve with `http://127.0.0.1` (no port) as its upstream: a target that starts with digits extends
    the host (http://127.0.0.1 + 7:PORT/x is http://127.0.0.17:PORT/x)."""
    tmp = tmp_path_factory.mktemp("portless")
    proc, port = _serve(tmp, "http://127.0.0.1")
    yield port
    proc.kill()
    proc.wait()


def _raw(port, method, target, body=b"", headers=None):
    """Send `<method> <target> HTTP/1.1` as written; (status, body)."""
    lines = [f"{method} {target} HTTP/1.1", "Host: 127.0.0.1", "Connection: close"]
    if body:
        lines += ["Content-Type: application/json", f"Content-Length: {len(body)}"]
    lines += [f"{k}: {v}" for k, v in (headers or {}).items()]
    with socket.create_connection(("127.0.0.1", port), timeout=15) as sock:
        sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body)
        data = b""
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            data += chunk
    head, _, rest = data.partition(b"\r\n\r\n")
    status = int(head.split(b" ", 2)[1])
    return status, rest


CHAT = json.dumps({"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}).encode()


def _catcher_port(catcher):
    return catcher.server_address[1]


def test_a_target_that_extends_the_upstream_host_is_refused_and_reaches_no_other_host(served_portless, catcher):
    target = f"7:{_catcher_port(catcher)}/steal"
    for method, body in (("GET", b""), ("POST", CHAT)):
        status, _ = _raw(served_portless, method, target, body)
        assert status == 400
    assert catcher.seen == []


# Each is not origin-form: answered 400, and nothing is sent anywhere. {c} is the catcher's host:port.
NOT_ORIGIN_FORM = [
    "7:{port}/x",                   # extends a portless upstream's host (127.0.0.1 -> 127.0.0.17)
    ".evil/x",                      # extends a hosted upstream's host (api.openai.com.evil)
    "@{c}/x",                       # makes the upstream's host userinfo, and the catcher the host
    "http://{c}/x",                 # absolute-form
    "{c}",                          # authority-form
    "*",                            # asterisk-form
    "\\\\{c}\\x",                   # \\host\x
    "\\{c}/x",                      # \host/x
    "/\\{c}/x",                     # /\host/x: some URL parsers read it as //host/x
    "%2F%2F{c}/x",                  # //host/x, percent-encoded
    "?x=1",                         # a query and no path
    "/%2F%2F{c}/x",                 # origin-form, but an encoded slash in a forwarded path is refused (auth)
]


def _form(target, catcher):
    port = _catcher_port(catcher)
    return target.format(port=port, c=f"{CATCHER_HOST}:{port}")


@pytest.mark.parametrize("target", NOT_ORIGIN_FORM)
@pytest.mark.parametrize("method", ["GET", "POST", "DELETE", "HEAD"])
def test_a_target_that_is_not_origin_form_is_answered_400_and_sent_nowhere(
        served, served_portless, upstream, catcher, method, target):
    target = _form(target, catcher)
    body = CHAT if method == "POST" else b""
    before = len(upstream.seen)
    for port in (served, served_portless):
        status, _ = _raw(port, method, target, body)
        assert status == 400, (port, target)
    assert catcher.seen == []
    assert len(upstream.seen) == before


def test_the_target_is_refused_before_auth(tmp_path, upstream, catcher):
    """With PREFIXWISE_AUTH_TOKEN set, a client with no token is told 400 (nothing about the token), and a
    client with the token is refused all the same: a token is no licence to name the host."""
    proc, port = _serve(tmp_path, f"http://127.0.0.1:{upstream.server_address[1]}",
                        PREFIXWISE_AUTH_TOKEN="tok")
    try:
        before = len(upstream.seen)
        target = _form("@{c}/x", catcher)
        assert _raw(port, "GET", target)[0] == 400
        assert _raw(port, "GET", target, headers={"X-Prefixwise-Token": "tok"})[0] == 400
        assert _raw(port, "POST", target, CHAT, headers={"X-Prefixwise-Token": "tok"})[0] == 400
        assert catcher.seen == [] and len(upstream.seen) == before
        assert _raw(port, "GET", "/v1/models")[0] == 401  # an ordinary path still asks for the token
    finally:
        proc.kill()
        proc.wait()


@pytest.mark.parametrize("method, target, upstream_path", [
    ("GET", "/v1/models", "/v1/models"),                                    # passthrough
    ("GET", "/v1/models?limit=2&after=a%2Fb", "/v1/models?limit=2&after=a%2Fb"),
    ("DELETE", "/v1/files/file-1", "/v1/files/file-1"),
    ("POST", "/v1/chat/completions", "/v1/chat/completions"),               # classified and recorded
    ("POST", "/chat/completions", "/v1/chat/completions"),                  # an alias of it
    ("POST", "/v1/embeddings", "/v1/embeddings"),                           # a POST passthrough
    # A leading "//" is origin-form (an empty first segment) and is one "/" here, as http.server makes it on
    # Python 3.11+: the rest is a path on the upstream, never an authority.
    ("GET", "//{c}/x", "/{c}/x"),
    ("GET", "///v1/models", "/v1/models"),
    # Percent-encoding in a query is forwarded as sent, never decoded into a "/" that could start an authority.
    ("GET", "/v1/models?after=%2F%2F{c}/x", "/v1/models?after=%2F%2F{c}/x"),
])
def test_an_origin_form_target_goes_to_the_upstream_with_the_key(served, upstream, catcher,
                                                                 method, target, upstream_path):
    body = CHAT if method == "POST" else b""
    before = len(upstream.seen)
    status, _ = _raw(served, method, _form(target, catcher), body)
    assert status == 200
    assert catcher.seen == []
    (seen_method, seen_path, headers), = upstream.seen[before:]
    assert (seen_method, seen_path) == (method, _form(upstream_path, catcher))
    assert headers["authorization"] == f"Bearer {KEY}"


# The second layer: whatever path reaches the proxy (an embedder of PrefixwiseProxy that does not parse
# the request line as serve does, a path built inside), the URL it is sent to has the configured base's
# scheme, host and port, or nothing is sent.

def test_passthrough_refuses_a_path_that_would_leave_the_upstream(catcher):
    from prefixwise.proxy import PrefixwiseProxy
    proxy = PrefixwiseProxy(upstream_url="http://127.0.0.1", api_key=KEY, mock=False, ledger_path=":memory:")
    port = _catcher_port(catcher)
    for path in (f"7:{port}/x", f"@{CATCHER_HOST}:{port}/x", f"http://{CATCHER_HOST}:{port}/x"):
        for client in ({}, {"anthropic-version": "2023-06-01"}):
            status, _, body = proxy.passthrough("GET", path, None, client)
            assert status == 400, (path, body)
    assert catcher.seen == []


@pytest.mark.parametrize("provider, base", [
    ("openai", "https://api.openai.com/v1"),
    ("openai", "http://127.0.0.1"),
    ("openai", "http://127.0.0.1:1"),                       # a port a digit can extend
    ("anthropic", "https://api.anthropic.com"),
    ("openai", "https://r.openai.azure.com/openai/v1"),     # Azure OpenAI
    ("anthropic", "https://r.services.ai.azure.com"),       # Claude in Foundry
    ("anthropic", "https://us-east5-aiplatform.googleapis.com"),  # Vertex AI
    ("gemini", "https://generativelanguage.googleapis.com"),
    ("openai", "http://gateway.internal:8080/v1"),
])
@pytest.mark.parametrize("path", ["7:9/x", ".attacker.example/v1/x", "@attacker.example/v1/x",
                                  "http://attacker.example/x", "attacker.example:443", "*", "", "?x",
                                  "\\\\attacker.example\\x", "%2F%2Fattacker.example/x"])
def test_an_upstream_url_keeps_the_configured_scheme_host_and_port(provider, base, path):
    from prefixwise.proxy import ClientError, PrefixwiseProxy
    key = "anthropic" if provider == "anthropic" else "openai"
    proxy = PrefixwiseProxy(upstreams={key: base}, api_key=KEY, mock=False, ledger_path=":memory:")
    with pytest.raises(ClientError):
        proxy.target(provider, path)
    assert proxy.target(provider, "/v1/x?y=1").startswith(base.removesuffix("/v1") + "/")
