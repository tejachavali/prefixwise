"""Named observations use the offline report, not the serving proxy's ledger."""

import json
import subprocess
import sys

import pytest

from prefixwise.auth import route_for
from prefixwise.client import Client, ClientError
from test_auth import PLUGIN, ROOT, TOKENS, Server, acme, admin, code_of, env_for, plugin_env, scoped_keys
from test_inspect import MARK, chat, otlp, waste
from test_registry import register

PATH = "/api/v1/apps/checkout-1/observe"


@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    root = tmp_path_factory.mktemp("exports")
    register(root, waste(0, "history_edit", 500), app="checkout-1")
    register(root, otlp(chat(1, prompt=500, prefixwise__first_token_ns=5000)), app="unpaired")
    return root


@pytest.fixture(scope="module")
def server(tmp_path_factory, registry):
    tmp_path = tmp_path_factory.mktemp("observe")
    proxy = Server(tmp_path, "--registry", str(registry), "--keys-file", str(scoped_keys(tmp_path)))
    try:
        yield proxy
    finally:
        proxy.stop()


@pytest.mark.parametrize("app", ["checkout-1", "unpaired"])
def test_observe_http_and_client_match_cli(server, registry, tmp_path, app):
    path = registry / app / "trace.jsonl"
    before = path.read_bytes(), path.stat().st_mtime_ns
    cli = subprocess.run([sys.executable, "-m", "prefixwise", "observe", "--registry", str(registry),
                          "--app", app, "--json"], cwd=tmp_path, env=env_for(tmp_path), check=True,
                         capture_output=True, timeout=30)
    status, data, headers = server.request("GET", f"/api/v1/apps/{app}/observe", bearer=TOKENS["read"])
    assert status == 200 and headers["Cache-Control"] == "no-store"
    assert data == json.loads(cli.stdout) == Client(server.url, token=TOKENS["admin"]).observe(app)
    assert set(data) == {"app", "source", "graph", "requests", "usage", "workload", "execution", "latency",
                         "observations"}
    assert data["usage"]["cached_tokens"] == (0 if app == "checkout-1" else None)
    assert MARK not in json.dumps(data) and str(registry) not in json.dumps(data)
    assert before == (path.read_bytes(), path.stat().st_mtime_ns)


def test_observe_openapi_matches_the_wire(server):
    spec = json.loads((ROOT / "docs/openapi/traces.json").read_text())
    op = spec["paths"]["/api/v1/apps/{app}/observe"]["get"]
    assert op["operationId"] == "observe"
    responses = op["responses"]
    for status in ("400", "401", "403", "404", "422"):
        error = responses[status]
        if "$ref" in error:
            error = spec["components"]["responses"][error["$ref"].split("/")[-1]]
        assert "schema" in error["content"]["application/json"]
    schema = responses["200"]["content"]["application/json"]["schema"]
    if "$ref" in schema:
        schema = spec["components"]["schemas"][schema["$ref"].split("/")[-1]]
    data = Client(server.url, token=TOKENS["read"]).observe("unpaired")
    assert set(schema["required"]) == schema["properties"].keys() == data.keys()


def test_observe_is_a_shared_read(server):
    rule = route_for("GET", PATH)
    assert (rule.template, rule.scope, rule.org) == ("/api/v1/apps/{id}/observe", "read", "refuse")
    assert "/api/v1/apps/<app>/observe" in server.request("GET", "/api/v1", token=TOKENS["read"])[1]["endpoints"]
    assert server.request("GET", PATH)[0] == 401
    for scope in ("proxy", "ingest"):
        assert server.request("GET", PATH, token=TOKENS[scope])[0] == 403


def test_observe_is_disabled_without_explicit_registry(tmp_path, registry):
    proxy = Server(tmp_path, "--keys-file", str(scoped_keys(tmp_path)), env={"PREFIXWISE_REGISTRY": str(registry)})
    try:
        with pytest.raises(ClientError) as err:
            Client(proxy.url, token=TOKENS["read"]).observe("checkout-1")
        assert err.value.status == 404
        assert "/api/v1/apps/<app>/observe" not in proxy.request("GET", "/api/v1", token=TOKENS["read"])[1]["endpoints"]
    finally:
        proxy.stop()


def test_org_bound_keys_cannot_observe(tmp_path, registry):
    proxy = Server(tmp_path, "--registry", str(registry), "--auth-plugin", PLUGIN, env=plugin_env())
    try:
        status, data, _ = acme(proxy, "GET", PATH)
        assert (status, code_of(data)) == (403, "org_mismatch")
        assert admin(proxy, "GET", PATH)[0] == 200
    finally:
        proxy.stop()


def test_observe_needs_no_local_ledger(tmp_path, registry):
    collector = Server(tmp_path, command="collect")
    try:
        proxy = Server(tmp_path, "--registry", str(registry), "--keys-file", str(scoped_keys(tmp_path)),
                       "--collector", collector.url)
        try:
            assert proxy.request("GET", "/api/v1/summary", token=TOKENS["read"])[0] == 409
            assert Client(proxy.url, token=TOKENS["read"]).observe("checkout-1")["source"] == "ledger"
        finally:
            proxy.stop()
    finally:
        collector.stop()


def test_observe_rejects_queries_and_bad_names_without_echoing(server):
    for name in ("..", f"%2F{MARK}", f"x_{MARK}", "UPPER", "a" * 64):
        status, data, _ = server.request("GET", f"/api/v1/apps/{name}/observe", token=TOKENS["read"])
        assert status == 400 and MARK not in json.dumps(data)
    status, data, _ = server.request("GET", f"/api/v1/apps/{MARK}/checkout-1/observe", token=TOKENS["read"])
    assert status == 404 and MARK not in json.dumps(data)
    for option in ("gpu_csv", "file", "registry", "since", "show_tool_names"):
        status, data, _ = server.request("GET", f"{PATH}?{option}=/{MARK}", token=TOKENS["read"])
        assert status == 400 and MARK not in json.dumps(data)


def test_client_observe_rejects_non_names(server):
    client = Client(server.url, token=TOKENS["read"])
    for name in ("", "../checkout-1", "checkout-1?x", "x/y", "a" * 64, None):
        with pytest.raises(ValueError):
            client.observe(name)


def test_missing_and_incomplete_exports_are_distinct_and_redacted(server, registry):
    register(registry, '{"' + MARK + '":', app="partial")
    (registry / "empty").mkdir()
    (registry / "linked").mkdir()
    (registry / "linked" / "trace.jsonl").symlink_to(registry / "checkout-1" / "trace.jsonl")
    for name, expected in ((MARK, 404), ("partial", 422), ("empty", 422), ("linked", 422)):
        status, data, _ = server.request("GET", f"/api/v1/apps/{name}/observe", token=TOKENS["read"])
        assert status == expected and data["error"]["message"]
        assert all(text not in json.dumps(data) for text in (MARK, str(registry), TOKENS["read"]))
