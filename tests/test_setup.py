"""Guided setup describes declarations, never the running app."""

import json
import os
import socket
import sys

import pytest

from prefixwise.cli import build_parser, main
from prefixwise.setup import SetupError, setup_v1


def test_minimal_app_cli_matches_v1(tmp_path, capsys):
    manifest = tmp_path / "requirements.txt"
    manifest.write_text("langchain>=0.3\nopenai==1.99.0\n")
    metadata = {"api_host": "api.openai.com"}
    args = ["setup", str(manifest), "--metadata", json.dumps(metadata)]
    assert main([*args, "--json"]) == 0
    raw = capsys.readouterr().out
    report = setup_v1([manifest], metadata=metadata)
    assert json.loads(raw) == report
    assert report["schema"] == "prefixwise.setup.v1"
    assert report["observed"] == {"dependencies": {"requirements": ["langchain", "openai"]},
                                  "metadata": {"api_host": "supplied"}}
    assert report["inferred"] == {"framework": ["langchain"], "provider": ["openai"]}
    assert report["unknown"] == {"gateway": "no_signal", "engine": "no_signal", "runtime": "not_observed"}
    assert "prefixwise diagnose --file" in report["next_evidence"]["runtime"]
    assert main(args) == 0
    text = capsys.readouterr().out
    for phrase in ("Observed", "Inferred", "Unknown", "Next evidence", "openai", "not proof"):
        assert phrase in text
    assert str(tmp_path) not in text + raw and "api.openai.com" not in text + raw


def test_python_and_js_do_not_pick_one_provider_or_trust_lookalikes(tmp_path):
    req = tmp_path / "requirements.txt"
    req.write_text('LangChain_Core>=0.3 ; python_version >= "3.10"\nLiteLLM[proxy]==1.75.0\n'
                   'vllm>=0.10 # serving\nopenai @ https://private.invalid/sdk.whl\n'
                   '# google-genai\n-r other.txt\nsglang-fork==1\n')
    js = tmp_path / "package.json"
    js.write_text(json.dumps({"name": "private-app", "dependencies": {"@anthropic-ai/sdk": "^0.52.0",
                              "@langchain/core": "~0.3.0", "openai": "^5", "ai-helper": "*"},
                              "devDependencies": {"@google/genai": "*"}, "scripts": {"start": "sglang"}}))
    report = setup_v1([req, js], metadata={"gateway": "litellm", "engine": "vllm"})
    assert report["observed"]["metadata"] == {"gateway": "litellm", "engine": "vllm"}
    assert report["observed"]["dependencies"]["npm"] == ["@anthropic-ai/sdk", "@langchain/core", "openai"]
    assert report["inferred"] == {"gateway": ["litellm"], "engine": ["vllm"], "framework": ["langchain"],
                                  "provider": ["anthropic", "openai"]}
    assert report["unknown"]["provider"] == "multiple_candidates"
    assert "route" in report["next_evidence"]["provider"]
    assert "LiteLLM" in report["next_evidence"]["gateway"]
    assert "vLLM" in report["next_evidence"]["engine"]
    assert "private" not in json.dumps(report)


@pytest.mark.skipif(sys.version_info < (3, 11), reason="stdlib TOML reader")
def test_pep621_ignores_extras_and_dev_tools(tmp_path):
    manifest = tmp_path / "pyproject.toml"
    manifest.write_text('''[project]
name = "example"
dependencies = [
    "google_genai>=1.2", "sglang[all]", "langgraph>=0.2",
]
[project.optional-dependencies]
test = ["anthropic"]
[tool.example]
provider = "openai"
''')
    report = setup_v1([manifest])
    assert report["inferred"] == {"framework": ["langgraph"], "engine": ["sglang"], "provider": ["gcp.gemini"]}


def test_js_only_alias_and_python_lookalikes(tmp_path):
    npm = tmp_path / "package.json"
    npm.write_text(json.dumps({"dependencies": {"ai": "^6.0.0", "@ai-sdk/anthropic": "^3.0.0",
                                               "openai": "npm:unrelated@^1", "vllm": "1"}}))
    result = setup_v1([npm])
    assert result["inferred"] == {"framework": ["vercel-ai-sdk"], "provider": ["anthropic"]}
    assert result["unknown"]["runtime"] == "not_observed"


def test_metadata_only_can_disagree_and_host_is_not_a_substring():
    result = setup_v1(metadata={"provider": "anthropic", "api_host": "api.openai.com"})
    assert result["unknown"]["provider"] == "multiple_candidates"
    assert result["observed"]["metadata"]["provider"] == "anthropic"
    assert result["inferred"]["provider"] == ["openai"]
    assert setup_v1(metadata={"api_host": "api.openai.com.invalid"})["inferred"] == {}
    gateway = setup_v1(metadata={"api_host": "openrouter.ai"})
    assert gateway["inferred"] == {"gateway": ["openrouter"]}
    assert gateway["unknown"]["provider"] == "no_signal"


@pytest.mark.parametrize("continued", ["  >=0.42.0", "  @ https://private.invalid/sdk.whl"])
def test_requirements_join_before_matching_names(tmp_path, continued, capsys):
    path = tmp_path / "requirements.txt"
    path.write_text("openai==1.52.0\nanthropic \\\n" + continued + "\n")
    report = setup_v1([path])
    assert report["inferred"]["provider"] == ["anthropic", "openai"]
    assert report["unknown"]["provider"] == "multiple_candidates"
    assert "requirements" not in report["unknown"]
    assert main(["setup", str(path), "--json"]) == 0
    raw = capsys.readouterr().out
    assert json.loads(raw) == report and "private" not in raw


def test_continued_include_is_not_a_provider(tmp_path):
    path = tmp_path / "requirements.txt"
    path.write_text("-r \\\n  anthropic\n-c \\\nopenai\n")
    (tmp_path / "anthropic").write_text("google-genai\n")
    report = setup_v1([path])
    assert report["inferred"] == {}
    assert report["unknown"]["requirements"] == "unsupported_declarations"


@pytest.mark.parametrize("entry", ["openai=not_in_output", "anthropic>=", "openai @", "anthropic[broken",
                                    "openai>=1.0,<=", "openai; invalid", "openai \\", "anthropic==not-a-version",
                                    "openai>=2,<1", "anthropic==1,==2", "openai~=1", "openai @ not-a-url"])
def test_malformed_python_abstains_without_losing_valid_evidence(tmp_path, entry, capsys):
    path = tmp_path / "requirements.txt"
    path.write_text("langgraph>=0.2,<0.4\n" + entry + "\n")
    js = tmp_path / "package.json"
    js.write_text('{"dependencies":{"ai":"^5", "@google/genai":"1.1.0"}}')
    report = setup_v1([path, js])
    assert report["observed"]["dependencies"]["requirements"] == ["langgraph"]
    assert report["inferred"]["provider"] == ["gcp.gemini"]
    assert report["unknown"]["requirements"] == "unsupported_declarations"
    assert report["unknown"]["provider"] == "incomplete_input"
    assert main(["setup", str(path), str(js), "--json"]) == 0
    raw = capsys.readouterr().out
    assert json.loads(raw) == report and "not_in_output" not in raw
    assert main(["setup", str(path)]) == 0
    text = capsys.readouterr().out
    assert "unsupported declarations" in text and "not_in_output" not in text


def test_missing_js_versions_and_invalid_toml_requirements(tmp_path):
    path = tmp_path / "package.json"
    path.write_text('{"dependencies":{"openai":"", "@anthropic-ai/sdk":"^", "ai":"~5.0.0"}}')
    report = setup_v1([path])
    assert report["inferred"] == {"framework": ["vercel-ai-sdk"]}
    assert report["unknown"]["npm"] == "unsupported_declarations"
    if sys.version_info >= (3, 11):
        project = tmp_path / "pyproject.toml"
        project.write_text('[project]\ndependencies = ["vllm==", "anthropic>=", "openai~=1.2"]')
        report = setup_v1([project])
        assert report["inferred"] == {"provider": ["openai"]}
        assert report["unknown"]["pyproject"] == "unsupported_declarations"


@pytest.mark.parametrize("port", ["/synthetic/not_in_output.sock", ""])
def test_setup_ignores_server_port(monkeypatch, capsys, port):
    monkeypatch.setenv("PORT", port)
    assert main(["setup", "--metadata", '{"engine":"vllm"}', "--json"]) == 0
    output = capsys.readouterr()
    assert not output.err and "not_in_output" not in output.out
    assert json.loads(output.out) == setup_v1(metadata={"engine": "vllm"})
    assert os.environ["PORT"] == port


def test_setup_does_not_consult_server_settings(monkeypatch, capsys):
    get = os.environ.get

    def guard(key, default=None):
        if key in ("PORT", "PREFIXWISE_HOST", "PREFIXWISE_INTAKE_WORKERS"):
            pytest.fail("setup must not consult server settings")
        return get(key, default)

    monkeypatch.setattr(os.environ, "get", guard)
    assert main(["setup", "--metadata", '{"provider":"openai"}', "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == setup_v1(metadata={"provider": "openai"})


@pytest.mark.parametrize("command", ["serve", "collect"])
def test_bad_port_is_rejected_only_if_needed(command, monkeypatch, capsys):
    monkeypatch.setenv("PORT", "/synthetic/not_in_output.sock")
    parser = build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args([command])
    assert exc.value.code == 2 and "not_in_output" not in capsys.readouterr().err
    assert parser.parse_args([command, "--port", "9999"]).port == 9999


def test_server_parser_still_uses_integer_ports_and_secure_defaults(monkeypatch):
    for value in (None, "8110"):
        if value is None:
            monkeypatch.delenv("PORT", raising=False)
        else:
            monkeypatch.setenv("PORT", value)
        for command, default in (("serve", 8080), ("collect", 8081)):
            parser = build_parser()
            args = parser.parse_args([command])
            assert args.port == (int(value) if value is not None else default)
            assert args.host == "127.0.0.1" and not args.allow_unauthenticated
            assert parser.parse_args([command, "--port", "9000"]).port == 9000


def test_no_ambient_discovery_or_mutation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "requirements.txt").write_text("openai\n")
    (tmp_path / ".env").write_text("PROVIDER=anthropic\n")
    file = tmp_path / "package.json"
    file.write_text('{"dependencies":{"util":"1.0"}}')
    before = file.read_bytes()
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com")

    def forbidden(*args, **kwargs):
        pytest.fail("setup must not probe or enumerate")

    with monkeypatch.context() as m:
        m.setattr(os, "scandir", forbidden)
        m.setattr(os, "listdir", forbidden)
        m.setattr(socket, "getaddrinfo", forbidden)
        m.setattr(socket, "create_connection", forbidden)
        m.setattr(type(os.environ), "__iter__", forbidden)
        result = setup_v1([file])
    assert file.read_bytes() == before
    assert not result["inferred"]
    assert set(result["unknown"]) == {"framework", "gateway", "provider", "engine", "runtime"}
    assert set(result["next_evidence"]) == set(result["unknown"])


@pytest.mark.parametrize("contents", ['{"dependencies":[]}', '{"dependencies":{},"dependencies":{}}',
                                      '{"dependencies":{"openai":false}}', 'private-data', '[' * 2000])
def test_invalid_npm_manifest_does_not_echo_input(tmp_path, contents, capsys):
    manifest = tmp_path / "package.json"
    manifest.write_text(contents)
    assert main(["setup", "--json", str(manifest)]) == 2
    out = capsys.readouterr()
    assert not out.out and out.err and "private" not in out.err and str(tmp_path) not in out.err


def test_bad_arguments_and_metadata_do_not_echo_input(tmp_path, capsys):
    for args in ([str(tmp_path / "private.env")], [str(tmp_path / "requirements.txt")],
                 ["--json=private-data"], ["--unknown", str(tmp_path)], ["--metadata"],
                 ["--metadata", '{"api_key":"private-data"}'], ["--metadata", '{"provider":"private-data"}'],
                 ["--metadata", '{"provider":"openai","provider":"anthropic"}'],
                 ["--metadata", '{"api_host":"https://private-data@example.invalid"}'], []):
        assert main(["setup", "--json", *args]) == 2
        out = capsys.readouterr()
        assert not out.out and out.err and "private" not in out.err and str(tmp_path) not in out.err


def test_rejects_linked_or_special_files_before_reading(tmp_path):
    directory = tmp_path / "linked"
    directory.symlink_to(tmp_path)
    (tmp_path / "package.json").write_text("{}")
    with pytest.raises(SetupError):
        setup_v1([directory / "package.json"])
    target = tmp_path / ".env"
    target.write_text("anthropic")
    linked = tmp_path / "requirements.txt"
    linked.symlink_to(target)
    with pytest.raises(SetupError):
        setup_v1([linked])
    linked.unlink()
    os.link(target, linked)
    with pytest.raises(SetupError):
        setup_v1([linked])
    linked.unlink()
    os.mkfifo(linked)
    with pytest.raises(SetupError):
        setup_v1([linked])
