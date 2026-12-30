"""HTTP discovery and the CLI must describe exactly the same operator-owned registry."""
import json
import sqlite3
from pathlib import Path

import pytest

from prefixwise.cli import main
from test_auth import (PLUGIN, TOKENS, Server, acme, admin, key, plugin_env, run_briefly, scoped_keys,
                       until, write_keys)


APPS = '/api/v1/apps'


def test_discover_reads_only_names_and_matches_cli(tmp_path, capsys):
    root = tmp_path / 'private-registry'
    root.mkdir()
    server = Server(tmp_path, '--registry', str(root), '--keys-file', str(scoped_keys(tmp_path)))
    try:
        from prefixwise.client import Client
        client = Client(server.url, token=TOKENS['read'])
        assert client.discover() == {'apps': []}
        for name in ('returns', 'billing', 'NOT-AN-APP'):
            (root / name).mkdir()
            (root / name / 'trace.jsonl').write_text('a deliberately invalid private record')
        (root / 'alias').symlink_to(root / 'returns', target_is_directory=True)
        (root / 'extra').mkdir()
        (root / 'extra' / 'trace.jsonl').write_text('{}')
        (root / 'extra' / 'other').touch()
        assert main(['discover', '--registry', str(root), '--json']) == 0
        expected = json.loads(capsys.readouterr().out)
        assert expected == client.discover() == {'apps': ['billing', 'returns']}
        status, result, headers = server.request('GET', APPS, bearer=TOKENS['read'])
        assert (status, result) == (200, expected)
        assert headers['Cache-Control'] == 'no-store'
        assert server.request('GET', APPS)[0] == 401
        assert server.request('GET', APPS, token=TOKENS['ingest'])[0] == 403
        status, result, _ = server.request('GET', APPS+'?registry=other-private-path', token=TOKENS['read'])
        assert status == 400 and 'other-private-path' not in str(result)
        assert APPS in server.request('GET', '/api/v1', token=TOKENS['admin'])[1]['endpoints']
    finally:
        server.stop()


def test_discover_never_enables_itself_from_the_local_cli_default(tmp_path):
    server = Server(tmp_path, env={'PREFIXWISE_REGISTRY': str(tmp_path), 'PREFIXWISE_AUTH_TOKEN': 'local-test'})
    try:
        from prefixwise.client import Client, ClientError
        with pytest.raises(ClientError) as err:
            Client(server.url, token='local-test').discover()
        assert err.value.status == 404 and 'local-test' not in str(err.value)
        assert APPS not in server.request('GET', '/api/v1', token='local-test')[1]['endpoints']
    finally:
        server.stop()


def test_registry_requires_auth_and_rejects_org_bound_keys(tmp_path, monkeypatch):
    from prefixwise.proxy import serve
    monkeypatch.delenv('PREFIXWISE_AUTH_TOKEN', raising=False)
    monkeypatch.delenv('PREFIXWISE_KEYS_FILE', raising=False)
    with pytest.raises(SystemExit, match='--registry'):
        serve(ledger_path=':memory:', port=0, registry=str(tmp_path), mock=True, allow_unauthenticated=True)
    missing = tmp_path/'not-a-public-path'
    server = Server(tmp_path, '--registry', str(missing), '--auth-plugin', PLUGIN, env=plugin_env())
    try:
        assert acme(server, 'GET', APPS)[0] == 403
        status, payload, _ = admin(server, 'GET', APPS)
        assert status == 503 and missing.name not in str(payload)
    finally:
        server.stop()


@pytest.mark.parametrize('options, message', [
    ([], '--registry'),
    (['--allow-unauthenticated'], '--registry'),
    (['--keys-file', 'missing.json'], '--keys-file'),
    (['--auth-plugin', 'fake_authenticator:broken'], '--auth-plugin'),
])
def test_rejected_registry_start_creates_no_ledger_or_lock(tmp_path, options, message):
    code, output = run_briefly(tmp_path, 'serve', '--mock', '--port', '0', '--registry', '.', *options)
    assert code != 0 and message in output
    assert not list(tmp_path.iterdir())


def test_registry_refusal_preserves_a_legacy_ledger(tmp_path):
    from prefixwise.proxy import serve
    path = tmp_path / 'old.db'
    db = sqlite3.connect(path)
    db.execute('''CREATE TABLE entries (id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT, agent_id TEXT, provider TEXT, model TEXT, cause TEXT, legit INTEGER,
        prompt_tokens INTEGER, cached_tokens INTEGER, avoidable_tokens INTEGER,
        avoidable_cost REAL, task_success INTEGER, native_reason TEXT, classifier_version TEXT)''')
    db.execute("INSERT INTO entries (session_id, cause, prompt_tokens) VALUES ('sample', 'none', 10)")
    db.commit()
    db.close()
    before = path.read_bytes()
    with pytest.raises(SystemExit, match='--registry'):
        serve(port=0, registry=str(tmp_path), ledger_path=str(path), mock=True, allow_unauthenticated=True)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_registry_requires_auth_before_engine_detection(tmp_path, monkeypatch):
    from prefixwise import cli
    monkeypatch.setattr(cli, '_detect_engine', lambda *a, **kw: pytest.fail('unexpected engine probe'))
    with pytest.raises(SystemExit, match='--registry'):
        main(['serve', '--registry', str(tmp_path), '--upstream', 'http://127.0.0.1:1', '--port', '0'])


def test_registry_key_file_refresh(tmp_path):
    root = tmp_path / 'exports'
    root.mkdir()
    keys = scoped_keys(tmp_path)
    server = Server(tmp_path, '--registry', str(root), env={'PREFIXWISE_KEYS_FILE': str(keys)})
    try:
        assert server.request('GET', APPS, token=TOKENS['read'])[0] == 200
        write_keys(keys, [key('replacement', 'pwk_test-new', ['read'])])
        assert until(lambda: server.request('GET', APPS, token='pwk_test-new')[0] == 200)
        assert server.request('GET', APPS, token=TOKENS['read'])[0] == 401
    finally:
        server.stop()


def test_registry_plugin_loaded_once_and_legacy_token_still_works(tmp_path):
    root = tmp_path / 'exports'
    root.mkdir()
    (tmp_path / 'once.py').write_text('''from fake_authenticator import from_env

def create():
    with open('loaded', 'x'):
        return from_env()
''')
    server = Server(tmp_path, '--registry', str(root), '--auth-plugin', 'once:create',
                    env=plugin_env(PREFIXWISE_AUTH_TOKEN='local-test'))
    try:
        assert admin(server, 'GET', APPS)[:2] == (200, {'apps': []})
        assert server.request('GET', APPS, token='local-test')[:2] == (200, {'apps': []})
    finally:
        server.stop()


def test_discovery_contract():
    from prefixwise.auth import route_for
    doc = json.loads((Path(__file__).resolve().parents[1]/'docs'/'openapi'/'traces.json').read_text())
    op = doc['paths'][APPS]['get']
    assert doc['openapi'].startswith('3.') and op['operationId'] == 'discover'
    names = op['responses']['200']['content']['application/json']['schema']['properties']['apps']
    assert names['type'] == 'array' and names['items']['type'] == 'string'
    assert route_for('GET', APPS).template == APPS


@pytest.mark.parametrize('url', ['ftp://localhost', 'http://example.org', 'http://127.0.0.1.example.org',
                                 'https://user:pass@example.org', 'https://example.org/query?secret=x'])
def test_client_refuses_unsafe_destinations_before_sending(url):
    from prefixwise.client import Client
    with pytest.raises(ValueError):
        Client(url, token='only-a-test')


def test_discovery_lists_error_payloads_for_generated_clients():
    doc = json.loads((Path(__file__).resolve().parents[1]/'docs'/'openapi'/'traces.json').read_text())
    responses = doc['paths'][APPS]['get']['responses']
    for status in ('400', '401', '403', '404', '503'):
        schema = responses[status]['content']['application/json']['schema']
        assert schema == {'$ref': '#/components/schemas/Error'}
    assert 'error' in doc['components']['schemas']['Error']['required']
