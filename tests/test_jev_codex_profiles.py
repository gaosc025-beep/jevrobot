import asyncio
import json
import subprocess
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from cap_policy.agents import agent_client, codex_profiles, gpt_source
from jev_robot import codex_control
from jev_robot.app import create_app


@pytest.fixture
def profiles(tmp_path, monkeypatch):
    folder = tmp_path / 'profiles'
    folder.mkdir()
    monkeypatch.setenv('JEV_CODEX_PROFILES', str(folder))
    monkeypatch.delenv('CAP_GPT_SOURCE', raising=False)
    monkeypatch.setenv('CAP_AGENT_BASE_URL', 'https://other.invalid/v1')
    monkeypatch.setenv('CAP_AGENT_API_KEY', 'other-key')
    (folder / 'bridge.toml').write_text('''url="https://relay.invalid/v1"
model="vision"
[keys.mine]
api_key="first-test"
actor_key="first-actor"
[keys.dad]
api_key="second-test"
actor_key="second-actor"
''')
    (folder / 'api.toml').write_text('url="https://api.openai.com/v1"\napi_key="sk-official"\nmodel="vision"')
    (folder / 'chatgpt.toml').write_text('model="vision"')
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('CODEX_HOME', str(home))
    (home / 'auth.json').write_text('{"tokens":{"access_token":"fake-login"}}')
    project = tmp_path / 'gpt'
    project.mkdir()
    path = project / 'agents.toml'
    path.write_text('[connection]\nmodel="vision"\n[planner]\nenabled=true\n')
    monkeypatch.setattr(agent_client, 'agents_config_path', lambda *_: path)
    monkeypatch.setattr('jev_robot.app.agents_config_path', lambda *_: path)
    monkeypatch.setattr('jev_robot.understanding.agents_config_path', lambda *_: path)
    return path


def test_switcher_display_names_keep_distinct_ids(profiles):
    assert codex_profiles.choices(cli=True) == {
        'profile:api': 'OpenAI API',
        'profile:bridge:mine': 'Bridge API · mine',
        'profile:bridge:dad': 'Bridge API · dad',
        'profile:chatgpt': 'ChatGPT 账号 · default',
    }


def test_sources_are_isolated(profiles):
    for name, label in [('mine', 'first'), ('dad', 'second')]:
        profile = 'profile:bridge:' + name
        gpt_source.set_source(profile, profiles)
        cfg = agent_client.load_config(path=profiles)
        assert cfg.base_url == 'https://relay.invalid/v1'
        assert cfg.api_key == label + '-test'
        assert cfg.headers == {codex_profiles.ACTOR: label + '-actor'}
        assert json.loads((profiles.parent / 'gpt-source.json').read_text()) == {'source': profile}
    official = agent_client.load_config(path=profiles, api_source='profile:api')
    assert official.api_key == 'sk-official' and not official.headers
    assert official.base_url == codex_profiles.OFFICIAL
    for invalid in ('profile:chatgpt:missing', 'profile:bridge:missing', 'profile:../api'):
        with pytest.raises(agent_client.AgentError):
            gpt_source.set_source(invalid, profiles)


def test_isolated_codex_session(profiles, monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'unrelated')
    options = dict(codex_source='profile:bridge:dad', instruction='demo')
    with codex_control.cli_session(options, 'fixture') as (session, env):
        args = codex_control.command('http://localhost/mcp', session)
        assert 'model_providers.jev.env_http_headers.x-openai-actor-authorization="JEV_PROFILE_HEADER_0"' in args
        assert 'second-test' not in str(args) and 'second-actor' not in str(args)
        assert env['JEV_PROFILE_TOKEN'] == 'second-test'
        assert env['JEV_PROFILE_HEADER_0'] == 'second-actor'
        assert 'OPENAI_API_KEY' not in env
        assert session['gpt_model'] == 'vision'
    assert '_overrides' not in options


def test_web_lists_and_persists_only_identifiers(profiles, tmp_path, monkeypatch):
    monkeypatch.setattr(codex_control, 'verify_source', Mock())
    app = create_app(tmp_path / 'work')
    runs = app.state.run_service
    monkeypatch.setattr(runs, '_run_dir', lambda run_id: tmp_path / run_id)
    monkeypatch.setattr(codex_control, 'require_codex', lambda: None)
    def start(*args, program, **kwargs):
        assert 'profile:bridge:mine' in program.source and 'first-test' not in program.source
        return {'id': 'test-run'}
    monkeypatch.setattr(runs, 'start', start)
    with TestClient(app) as client:
        response = client.get('/api/status')
        assert response.status_code == 200
        for secret in ('first-test', 'second-actor', 'fake-login', 'sk-official', 'relay.invalid'):
            assert secret not in response.text
        assert 'profile:chatgpt' in {s['id'] for s in response.json()['codex_sources']}
        response = client.post('/api/gpt-source', json={'source': 'profile:bridge:dad'})
        assert response.json()['source'] == 'profile:bridge:dad'
        body = dict(task_id='libero_spatial/0', control_mode='codex-tools', consent=True)
        assert client.post('/api/runs', json=dict(body, codex_source='profile:bridge:no')).status_code == 400
        assert client.post('/api/runs', json=dict(body, codex_source='profile:bridge:mine')).status_code == 201
        assert 'first-test' not in (tmp_path / 'test-run/jev/execution.json').read_text()


def test_chatgpt_alias_never_falls_back_to_live_login(profiles, monkeypatch, tmp_path):
    home = tmp_path / 'home'
    store = home / 'auth-switch'
    store.mkdir()
    def login(account, token):
        return json.dumps({'tokens': {'account_id': account, 'access_token': token}})
    first = login('first', 'first-credential')
    second = login('second', 'second-credential')
    (store / 'chatgpt.json').write_text(first)
    (store / 'chatgpt.work.json').write_text(second)
    live = home / 'auth.json'
    live.write_text(login('first', 'refreshed-first'))
    sources = codex_control.source_options()
    assert 'profile:chatgpt:work' in {s['id'] for s in sources}
    assert 'credential' not in str(sources)
    assert codex_profiles.chatgpt_auth()[0] == live
    assert 'profile:chatgpt:work' not in codex_profiles.choices()
    options = dict(codex_source='profile:chatgpt:work', instruction='demo')
    with codex_control.cli_session(options, 'fixture') as (session, env):
        from pathlib import Path
        auth = Path(env['CODEX_HOME']) / 'auth.json'
        assert auth.read_text() == second
        auth.write_text(login('second', 'rotated'))
    assert 'rotated' in (store / 'chatgpt.work.json').read_text()
    assert (store / 'chatgpt.json').read_text() == first
    assert 'refreshed-first' in live.read_text()
    (store / 'chatgpt.work.json').unlink()
    with pytest.raises(ValueError):
        with codex_control.cli_session(options, 'fixture'):
            pytest.fail('missing profile must not use the other account')


def test_current_source_follows_switch_and_pins_work(profiles, tmp_path, monkeypatch):
    monkeypatch.setattr(codex_control, 'verify_source', Mock())
    home = tmp_path / 'home'
    config = home / 'config.toml'
    config.write_text('''model_provider="OpenAI"
[model_providers.OpenAI]
requires_openai_auth=false
base_url="https://relay.invalid/v1"
experimental_bearer_token="second-test"
http_headers={x-openai-actor-authorization="second-actor"}
''')
    assert codex_profiles.current_source() == 'profile:bridge:dad'
    with codex_control.cli_session({}, 'fixture') as (session, env):
        assert session['codex_source'] == 'profile:bridge:dad'
        assert env['JEV_PROFILE_TOKEN'] == 'second-test'
    config.write_text(config.read_text().replace('second-actor', 'first-actor'))
    with pytest.raises(ValueError, match='无法匹配'):
        with codex_control.cli_session({}, 'fixture'):
            pytest.fail('mismatched provider should not fall back')
    config.write_text('model_provider="OpenAI"\n[model_providers.OpenAI]\nrequires_openai_auth=true\n')
    live = home / 'auth.json'
    live.write_text('{"OPENAI_API_KEY":"sk-official"}')
    assert codex_profiles.current_source() == 'profile:api'
    store = home / 'auth-switch'
    store.mkdir()
    (store / 'chatgpt.json').write_text('{"tokens":{"account_id":"first","access_token":"default"}}')
    live.write_text('{"tokens":{"account_id":"second","access_token":"fake-work"}}')
    (store / 'chatgpt.work.json').write_bytes(live.read_bytes())
    assert codex_profiles.current_source() == 'profile:chatgpt:work'
    for key in ('OPENAI_API_KEY', 'OPENAI_BASE_URL', 'CODEX_PERSISTENT_APP_SERVER', 'JEV_PROFILE_TOKEN', 'JEV_PROFILE_HEADER_0'):
        monkeypatch.setenv(key, 'unrelated')
    with codex_control.cli_session({}, 'fixture') as (session, env):
        assert session['codex_source'] == 'profile:chatgpt:work'
        assert session['_overrides']['model_provider'] == 'openai'
        assert session['_overrides']['forced_login_method'] == 'chatgpt'
        assert 'unrelated' not in env.values()
        assert 'CAP_AGENT_API_KEY' not in env
    app = create_app(tmp_path / 'work')
    runs = app.state.run_service
    monkeypatch.setattr(codex_control, 'require_codex', lambda: None)
    monkeypatch.setattr(runs, '_run_dir', lambda run_id: tmp_path / run_id)
    monkeypatch.setattr(runs, 'start', lambda *args, **kwargs: {'id': 'pinned'})
    with TestClient(app) as client:
        status = client.get('/api/status')
        assert status.json()['codex_current'] == {'id': 'profile:chatgpt:work', 'error': None}
        assert 'fake-work' not in status.text
        body = dict(task_id='libero_spatial/0', control_mode='codex-tools', consent=True)
        assert client.post('/api/runs', json=body).status_code == 201
        saved = json.loads((tmp_path / 'pinned/jev/execution.json').read_text())
        assert saved['codex_source'] == 'profile:chatgpt:work'
        live.write_text('{"OPENAI_API_KEY":"unmatched"}')
        assert client.post('/api/runs', json=body).status_code == 400
        assert client.post('/api/runs', json=dict(body, codex_source='profile:chatgpt:work')).status_code == 201


def test_expired_source_requires_authorization_before_start(profiles, tmp_path, monkeypatch):
    app = create_app(tmp_path / 'work')
    runs = app.state.run_service
    start = Mock(return_value={'id': 'verified'})
    monkeypatch.setattr(runs, 'start', start)
    monkeypatch.setattr(runs, '_run_dir', lambda run_id: tmp_path / run_id)
    monkeypatch.setattr(codex_control, 'require_codex', lambda: None)
    monkeypatch.setattr(codex_control.Path, 'home', staticmethod(lambda: tmp_path))
    (tmp_path / 'codex').mkdir()
    (tmp_path / 'codex/codex-switch').touch()
    check = Mock(return_value=subprocess.CompletedProcess([], 20))
    monkeypatch.setattr(codex_control.subprocess, 'run', check)
    with TestClient(app) as client:
        source = {'source': 'profile:chatgpt'}
        body = dict(task_id='libero_spatial/0', control_mode='codex-tools', consent=True, codex_source=source['source'])
        for url, payload in [('/api/codex-source/verify', source), ('/api/runs', body)]:
            response = client.post(url, json=payload)
            assert response.status_code == 401
            assert response.json()['login'] is True
            assert 'fake-login' not in response.text
        start.assert_not_called()
        check.reset_mock()
        assert client.post('/api/codex-source/renew', json={'source': 'profile:bridge:mine'}).status_code == 400
        assert client.post('/api/codex-source/renew', json=source, headers={'Origin': 'https://other.invalid'}).status_code == 403
        check.assert_not_called()
        check.return_value = subprocess.CompletedProcess([], 0)
        assert client.post('/api/codex-source/renew', json=source).json()['verified']
        assert check.call_args.args[0][1:] == ['renew-chatgpt', 'profile:chatgpt']
        assert client.post('/api/runs', json=body).status_code == 201
        start.assert_called_once()
        check.return_value = subprocess.CompletedProcess([], 21)
        response = client.post('/api/gpt-source', json={'source': 'profile:bridge:mine'})
        assert response.status_code == 400 and not response.json()['login']
        assert not (profiles.parent / 'gpt-source.json').exists()


def test_gpt_menu_and_chatgpt_login(profiles, monkeypatch, tmp_path):
    monkeypatch.setenv('JEV_CODEX_BIN', 'true')
    check = Mock()
    monkeypatch.setattr(codex_control, 'verify_source', check)
    (tmp_path / 'profiles/proxy.toml').write_text('url="https://proxy.invalid/v1"\nmodel="vision"\napi_key="proxy-test"')
    source = 'profile:chatgpt'
    with TestClient(create_app(tmp_path / 'work')) as client:
        menu = client.get('/api/status').json()
        assert {s['id'] for s in menu['gpt_source']['options']} == {s['id'] for s in menu['codex_sources']}
        assert {s['id'].split(':')[1] for s in menu['gpt_source']['options']} == {'chatgpt','api','bridge','proxy'}
        check.side_effect = codex_control.SourceCheckError(source, 20)
        response = client.post('/api/gpt-source', json={'source':source})
        assert response.status_code == 401 and response.json()['login']
        assert not (profiles.parent / 'gpt-source.json').exists()
        check.side_effect = None
        response = client.post('/api/gpt-source', json={'source':source})
        assert response.status_code == 200 and response.json()['source'] == source
        check.assert_called_with(source)
        assert 'fake-login' not in response.text
        assert json.loads((profiles.parent / 'gpt-source.json').read_text()) == {'source':source}
        assert client.get('/api/status').json()['gpt_configured']


def test_chatgpt_vision_completion_uses_selected_account_and_never_http(profiles, monkeypatch, tmp_path):
    store = tmp_path / 'home/auth-switch'
    store.mkdir()
    account = store / 'chatgpt.work.json'
    account.write_text('{"tokens":{"access_token":"work-test"}}')
    cli = tmp_path / 'codex'
    cli.write_text('''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
args = sys.argv
def arg(key):
    return args[args.index(key)+1]
assert 'work-test' in (Path(os.environ['CODEX_HOME'])/'auth.json').read_text()
assert 'CAP_AGENT_API_KEY' not in os.environ and 'OPENAI_API_KEY' not in os.environ
assert 'JEV_ROBOT_MCP_TOKEN' not in os.environ and 'mcp_servers' not in str(args)
assert 'work-test' not in str(args)
assert arg('--model')=='vision' and 'model_reasoning_effort="medium"' in args
assert '--ephemeral' in args and '--ignore-user-config' in args
assert arg('--sandbox')=='read-only' and 'forced_login_method="chatgpt"' in args
assert json.loads(Path(arg('--output-schema')).read_text()) == {'type':'object'}
assert [Path(args[i+1]).read_bytes() for i,k in enumerate(args) if k=='--image'] == [b'camera',b'depth']
prompt = sys.stdin.read()
assert 'test-system' in prompt and 'test-user' in prompt
Path(arg('--output-last-message')).write_text('{"ok":true}')
print(json.dumps({'type':'turn.completed','usage':{'input_tokens':20,'cached_input_tokens':5,'output_tokens':4}}))
''')
    cli.chmod(0o700)
    monkeypatch.setenv('JEV_CODEX_BIN',str(cli))
    monkeypatch.setenv('OPENAI_API_KEY','unrelated')
    gpt_source.set_source('profile:chatgpt:work',profiles)
    from jev_robot.waypoint_planner import planner_config
    config = planner_config(reasoning_effort='medium', require_images=True)
    assert config.via_codex and not config.api_key and not config.base_url and not config.headers
    events = []
    wire = []
    client = agent_client.RelayClient(config, timeout_mode='idle', response_observer=wire.append)
    monkeypatch.setattr(client,'_request',Mock(side_effect=AssertionError('no HTTP fallback')))
    def generate():
        return asyncio.run(client.generate('test-system','test-user',[b'camera', b'depth'],
                          on_request=events.append,output_schema={'type':'object'}))
    assert generate() == {'text':'{"ok":true}', 'model':'vision',
                          'usage':{'input_tokens':20,'cached_tokens':5,'output_tokens':4}}
    assert [event['status'] for event in events] == ['started','succeeded']
    assert json.loads(wire[0]['body'])['usage']['cached_tokens']==5
    account.unlink()
    with pytest.raises(agent_client.AgentError,match='ChatGPT'):
        generate()
