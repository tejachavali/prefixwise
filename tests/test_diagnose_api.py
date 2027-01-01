"""Diagnose over HTTP (#465): a registered export by name, or one trace sent in the body. The same offline report as
`prefixwise diagnose --json`; never a path, nothing kept, nothing of the trace in an error."""

import json
import subprocess
import sys

import pytest

from prefixwise import registry, trace_file
from prefixwise.auth import route_for
from prefixwise.client import Client, ClientError
from test_auth import PLUGIN, ROOT, TOKENS, Server, acme, admin, code_of, env_for, plugin_env, scoped_keys
from test_inspect import MARK, chat, otlp, waste, write
from test_registry import register

PATH = "/api/v1/apps/checkout-1/diagnose"
TOOL = "lookup"  # the example's tool: shown only with --show-tool-names, which HTTP does not offer


def tools_trace():
    out = subprocess.run([sys.executable, str(ROOT / "examples/agent_trace.py")], check=True, capture_output=True,
                         timeout=30)
    return json.loads(out.stdout)


TRACES = {"ledger": [waste(0, "history_edit", 500)], "otlp": [otlp(chat(1, prompt=500))], "tools": [tools_trace()]}


def text(docs) -> str:
    return "\n".join(json.dumps(d) for d in docs) + "\n"


@pytest.fixture(scope="module")
def registry_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("exports")
    register(root, *TRACES["ledger"], app="checkout-1")
    register(root, *TRACES["tools"], app="tools")
    return root


@pytest.fixture(scope="module")
def server(tmp_path_factory, registry_root):
    tmp_path = tmp_path_factory.mktemp("diagnose")
    proxy = Server(tmp_path, "--registry", str(registry_root), "--keys-file", str(scoped_keys(tmp_path)))
    try:
        yield proxy
    finally:
        proxy.stop()


def cli(tmp_path, *args):
    out = subprocess.run([sys.executable, "-m", "prefixwise", "diagnose", *args, "--json"], cwd=tmp_path,
                         env=env_for(tmp_path), check=True, capture_output=True, timeout=30)
    return json.loads(out.stdout)


@pytest.mark.parametrize("app", ["checkout-1", "tools"])
def test_registered_diagnosis_over_http_and_client_matches_cli(server, registry_root, tmp_path, app):
    path = registry_root / app / "trace.jsonl"
    before = path.read_bytes(), path.stat().st_mtime_ns, sorted(p.name for p in registry_root.iterdir())
    expected = cli(tmp_path, "--registry", str(registry_root), "--app", app)
    status, data, headers = server.request("GET", f"/api/v1/apps/{app}/diagnose", bearer=TOKENS["read"])
    assert status == 200 and headers["Cache-Control"] == "no-store"
    assert data == expected == Client(server.url, token=TOKENS["admin"]).diagnose(app)
    assert set(data) == {"app", "source", "graph", "review", "workload", "execution", "latency", "observations",
                         "findings"}
    wire = json.dumps(data)
    assert all(s not in wire for s in (MARK, TOOL, str(registry_root)))
    assert before == (path.read_bytes(), path.stat().st_mtime_ns, sorted(p.name for p in registry_root.iterdir()))


@pytest.mark.parametrize("kind", sorted(TRACES))
def test_a_sent_trace_is_diagnosed_as_the_cli_diagnoses_the_file(server, tmp_path, kind):
    body = text(TRACES[kind])
    path = write(tmp_path, *TRACES[kind])
    expected = cli(tmp_path, str(path))
    status, data, _ = server.request("POST", "/api/v1/diagnose", body={"trace": body}, token=TOKENS["read"])
    assert status == 200 and data == expected and data["app"] == "file"
    client = Client(server.url, token=TOKENS["read"])
    assert client.diagnose_trace(body) == client.diagnose_trace(body.encode()) == expected
    wire = json.dumps(data)
    assert MARK not in wire and TOOL not in wire and str(tmp_path) not in wire
    if kind == "tools":  # the names are in the trace, and the CLI shows them only when asked
        assert TOOL in json.dumps(registry.diagnose_file(path, show_tool_names=True))


def test_a_sent_trace_is_not_kept(server, tmp_path):
    def entries():
        return sorted(str(p) for p in tmp_path.parent.rglob("*") if "diagnose" in str(p))

    before = entries()
    status, data, _ = server.request("GET", "/api/v1/summary", token=TOKENS["read"])
    rows = data["summary"]["requests"]
    assert server.request("POST", "/api/v1/diagnose", body={"trace": text(TRACES["otlp"])},
                          token=TOKENS["read"])[0] == 200
    assert server.request("GET", "/api/v1/summary", token=TOKENS["read"])[1]["summary"]["requests"] == rows
    assert entries() == before


def test_routes_scopes_and_the_endpoint_list(server):
    rule = route_for("GET", PATH)
    assert (rule.template, rule.scope, rule.org) == ("/api/v1/apps/{id}/diagnose", "read", "refuse")
    rule = route_for("POST", "/api/v1/diagnose")
    assert (rule.template, rule.scope, rule.org) == ("/api/v1/diagnose", "read", "none")
    assert "/api/v1/apps/<app>/diagnose" in server.request("GET", "/api/v1", token=TOKENS["read"])[1]["endpoints"]
    body = {"trace": text(TRACES["otlp"])}
    assert server.request("GET", PATH)[0] == 401
    assert server.request("POST", "/api/v1/diagnose", body=body)[0] == 401
    for scope in ("proxy", "ingest"):
        assert server.request("GET", PATH, token=TOKENS[scope])[0] == 403
        assert server.request("POST", "/api/v1/diagnose", body=body, token=TOKENS[scope])[0] == 403


@pytest.mark.parametrize("body", [{}, {"trace": None}, {"trace": {"resourceSpans": []}},
                                  {"trace": "x", "path": f"/{MARK}"}, {"trace": "x", "file": f"/{MARK}"},
                                  {"trace": "x", "app": "checkout-1"}, {"trace": "x", "show_tool_names": True},
                                  {"trace": "x", "gpu_csv": f"/{MARK}"}])
def test_only_the_trace_is_taken(server, body):
    status, data, _ = server.request("POST", "/api/v1/diagnose", body=body, token=TOKENS["read"])
    assert status == 400 and data["error"]["message"] and MARK not in json.dumps(data)


@pytest.mark.parametrize("trace", ['{"' + MARK + '":', f"not json {MARK}\n", "", "\n\n",
                                   text(TRACES["otlp"]) + text(TRACES["ledger"]),  # spans and rows mixed
                                   json.dumps({"resourceSpans": [{"resource": {}, "scopeSpans": []}]})])
def test_an_unreadable_trace_is_a_422_that_repeats_nothing(server, trace):
    status, data, _ = server.request("POST", "/api/v1/diagnose", body={"trace": trace}, token=TOKENS["read"])
    assert status == 422 and data["error"]["message"] and MARK not in json.dumps(data)


def test_an_oversized_trace_is_a_413(server):
    trace = "x" * (trace_file.MAX_BYTES + 1)
    status, data, _ = server.request("POST", "/api/v1/diagnose", body={"trace": trace}, token=TOKENS["read"])
    assert status == 413 and "bytes" in data["error"]["message"]


def test_client_checks_its_input_before_sending(server):
    client = Client(server.url, token=TOKENS["read"])
    for trace in (None, 3, {"resourceSpans": []}, b"\xff\xfe"):
        with pytest.raises(ValueError):
            client.diagnose_trace(trace)
    for name in ("", "../checkout-1", "checkout-1?x", "x/y", "a" * 64, None):
        with pytest.raises(ValueError):
            client.diagnose(name)
    with pytest.raises(ClientError) as err:
        client.diagnose_trace('{"' + MARK + '":')
    assert err.value.status == 422 and MARK not in str(err.value)


def test_registered_diagnosis_rejects_queries_bad_names_and_missing_apps(server):
    for name in ("..", f"%2F{MARK}", f"x_{MARK}", "UPPER", "a" * 64):
        status, data, _ = server.request("GET", f"/api/v1/apps/{name}/diagnose", token=TOKENS["read"])
        assert status == 400 and MARK not in json.dumps(data)
    for option in ("gpu_csv", "file", "registry", "show_tool_names"):
        status, data, _ = server.request("GET", f"{PATH}?{option}=/{MARK}", token=TOKENS["read"])
        assert status == 400 and MARK not in json.dumps(data)
    status, data, _ = server.request("GET", f"/api/v1/apps/missing-{MARK[:5]}/diagnose", token=TOKENS["read"])
    assert status == 404 and MARK not in json.dumps(data)


def test_without_a_registry_only_the_registered_form_is_off(tmp_path, registry_root):
    proxy = Server(tmp_path, "--keys-file", str(scoped_keys(tmp_path)),
                   env={"PREFIXWISE_REGISTRY": str(registry_root)})
    try:
        client = Client(proxy.url, token=TOKENS["read"])
        with pytest.raises(ClientError) as err:
            client.diagnose("checkout-1")
        assert err.value.status == 404
        assert "/api/v1/apps/<app>/diagnose" not in proxy.request("GET", "/api/v1", token=TOKENS["read"])[1]["endpoints"]
        assert client.diagnose_trace(text(TRACES["otlp"]))["app"] == "file"
    finally:
        proxy.stop()


def test_org_bound_keys_may_send_a_trace_but_not_read_the_registry(tmp_path, registry_root):
    proxy = Server(tmp_path, "--registry", str(registry_root), "--auth-plugin", PLUGIN, env=plugin_env())
    try:
        status, data, _ = acme(proxy, "GET", PATH)
        assert (status, code_of(data)) == (403, "org_mismatch")
        assert admin(proxy, "GET", PATH)[0] == 200
        status, data, _ = acme(proxy, "POST", "/api/v1/diagnose", body={"trace": text(TRACES["otlp"])})
        assert status == 200 and data["app"] == "file"
    finally:
        proxy.stop()


def test_a_sent_trace_needs_no_local_ledger(tmp_path, registry_root):
    collector = Server(tmp_path, command="collect")
    try:
        proxy = Server(tmp_path, "--registry", str(registry_root), "--keys-file", str(scoped_keys(tmp_path)),
                       "--collector", collector.url)
        try:
            assert proxy.request("GET", "/api/v1/summary", token=TOKENS["read"])[0] == 409
            client = Client(proxy.url, token=TOKENS["read"])
            assert client.diagnose_trace(text(TRACES["ledger"]))["source"] == "ledger"
            assert client.diagnose("checkout-1")["source"] == "ledger"
        finally:
            proxy.stop()
    finally:
        collector.stop()


def test_openapi_matches_the_wire(server):
    spec = json.loads((ROOT / "docs/openapi/traces.json").read_text())
    client = Client(server.url, token=TOKENS["read"])
    for path, method, op_id, data in (("/api/v1/apps/{app}/diagnose", "get", "diagnose", client.diagnose("tools")),
                                      ("/api/v1/diagnose", "post", "diagnoseTrace",
                                       client.diagnose_trace(text(TRACES["otlp"])))):
        op = spec["paths"][path][method]
        assert op["operationId"] == op_id
        for status, error in op["responses"].items():
            if status in ("200", "default"):
                continue
            if "$ref" in error:
                error = spec["components"]["responses"][error["$ref"].split("/")[-1]]
            assert "schema" in error["content"]["application/json"]
        schema = op["responses"]["200"]["content"]["application/json"]["schema"]
        schema = spec["components"]["schemas"][schema["$ref"].split("/")[-1]]
        assert set(schema["required"]) == schema["properties"].keys() == data.keys()
    body = spec["paths"]["/api/v1/diagnose"]["post"]["requestBody"]["content"]["application/json"]["schema"]
    assert body["required"] == ["trace"] and body["additionalProperties"] is False
