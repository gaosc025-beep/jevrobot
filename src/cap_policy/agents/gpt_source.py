"""Select the GPT destination without sharing credentials between sources."""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

from . import codex_profiles

SOURCES = {'relay': '中转站 API', 'openai': 'OpenAI 官方 API'}
OPENAI_BASE_URL = 'https://api.openai.com/v1'


def _valid_source(value):
    from cap_policy.agents.agent_client import AgentError

    if not isinstance(value, str) or (value not in SOURCES and value not in codex_profiles.choices(cli=True)):
        raise AgentError('GPT 来源或密钥组不存在，请重新选择。')
    return value


def is_gpt_profile(path, connection=None):
    """Keep legacy custom profiles and DeepSeek independent of GPT preferences."""
    if connection is None:
        from cap_policy.agents.agent_client import tomllib

        try:
            connection = tomllib.loads(Path(path).read_text()).get('connection', {})
        except (OSError, ValueError, TypeError):
            connection = {}
    if not isinstance(connection, dict):
        return False
    return (Path(path).parent.name == 'gpt'
            or 'openai' in connection or 'gpt_source' in connection)


def selected_source(path, connection, *, override=None):
    from cap_policy.agents.agent_client import AgentError

    if override is not None:
        return _valid_source(override)
    if 'CAP_GPT_SOURCE' in os.environ:
        return _valid_source(os.environ['CAP_GPT_SOURCE'])
    preference = Path(path).parent / 'gpt-source.json'
    try:
        saved = json.loads(preference.read_text())
    except FileNotFoundError:
        return _valid_source(connection.get('gpt_source', 'relay'))
    except (OSError, ValueError) as exc:
        raise AgentError('无法读取 gpt-source.json 中的 GPT 来源选择。') from exc
    if not isinstance(saved, dict) or set(saved) != {'source'}:
        raise AgentError('gpt-source.json 应只包含 source 来源选择。')
    return _valid_source(saved['source'])


def resolve_connection(path, connection, *, override=None):
    """Build an isolated official connection; the existing connection is relay."""
    from cap_policy.agents.agent_client import AgentError

    if not is_gpt_profile(path, connection):
        if override is not None:
            raise AgentError('当前提供商不支持切换 GPT 来源。')
        return connection, None
    source = selected_source(path, connection, override=override)
    if source == 'relay':
        return connection, source
    if source.startswith(codex_profiles.PREFIX):
        try:
            profile = codex_profiles.read_profile(source, cli=True)
        except ValueError as exc:
            raise AgentError(str(exc)) from None
        if codex_profiles.is_chatgpt(source):
            from .codex_cli import binary

            if not binary():
                raise AgentError('找不到 Codex CLI，请设置 JEV_CODEX_BIN。')
            return dict(source='profile', model=profile.model, profile=profile, web_search='off'), source
        return dict(source='profile', base_url=profile.url, wire_api='responses',
                    model=profile.model, profile=profile,
                    web_search=connection.get('web_search', 'off')), source
    official = connection.get('openai', {})
    if not isinstance(official, dict):
        raise AgentError('connection.openai 应为独立的 OpenAI 官方连接配置。')
    official_base = official.get('base_url', OPENAI_BASE_URL)
    if (not isinstance(official_base, str) or official_base.rstrip('/') != OPENAI_BASE_URL
            or official.get('wire_api', 'responses') != 'responses'):
        raise AgentError('OpenAI 官方来源固定使用 https://api.openai.com/v1 和 responses 接口。')
    # Share only non-credential defaults. Relay bearer tokens, header files,
    # Codex inheritance and destination overrides must never reach this profile.
    resolved = {name: connection[name] for name in
                ('model', 'trust_env', 'proxy_env', 'web_search') if name in connection}
    resolved.update({name: official[name] for name in
                     ('model', 'trust_env', 'proxy_env', 'web_search') if name in official})
    resolved.update(source='direct', base_url=OPENAI_BASE_URL, wire_api='responses',
                    api_key_env='OPENAI_API_KEY', api_key_file='openai-apikey.txt')
    for name in ('api_key_env', 'api_key_file'):
        if name in official:
            value = official[name]
            if not isinstance(value, str) or not value.strip():
                raise AgentError('OpenAI 官方密钥环境变量或文件路径配置无效。')
            resolved[name] = value
    return resolved, source


def _profile_path(path):
    from cap_policy.agents.agent_client import agents_config_path

    return Path(path or agents_config_path('gpt')).expanduser()


def _document(path):
    from cap_policy.agents.agent_client import AgentError, tomllib

    try:
        connection = tomllib.loads(path.read_text())['connection']
        if not isinstance(connection, dict) or not is_gpt_profile(path, connection):
            raise ValueError
        return connection
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise AgentError('无法读取 GPT 连接配置，请检查 config/gpt/agents.toml。') from exc


def source_status(path=None):
    """Return safe local readiness only; no request or credential is exposed."""
    from cap_policy.agents.agent_client import AgentError, load_config

    path = _profile_path(path)
    connection = _document(path)
    try:
        source = selected_source(path, connection)
        error_message = None
    except AgentError as exc:
        source, error_message = None, str(exc)
    options = []
    # Keep existing project-only selections usable without duplicating the
    # official and relay entries in a codex-switch installation.
    choices = codex_profiles.choices(cli=True) or SOURCES
    for identifier, label in choices.items():
        try:
            config = load_config(path=path, api_source=identifier)
            configured = config.enabled
            error = None if configured else '当前 GPT 模型已禁用。'
        except AgentError as exc:
            configured, error = False, str(exc)
        options.append({'id': identifier, 'label': label,
                        'configured': configured, 'error': error})
    return {'source': source, 'locked': 'CAP_GPT_SOURCE' in os.environ, 'options': options,
            **({'legacy_label': SOURCES[source]} if source in SOURCES and source not in choices else {}),
            **({'error': error_message} if error_message else {})}


def set_source(source, path=None):
    """Persist only a source ID atomically, including an unconfigured source."""
    from cap_policy.agents.agent_client import AgentError

    source = _valid_source(source)
    if 'CAP_GPT_SOURCE' in os.environ:
        raise AgentError('GPT 来源由 CAP_GPT_SOURCE 环境变量固定，无法在页面修改。')
    path = _profile_path(path)
    _document(path)
    destination = path.parent / 'gpt-source.json'
    temporary = destination.with_suffix('.' + uuid.uuid4().hex + '.tmp')
    try:
        temporary.write_text(json.dumps({'source': source}, ensure_ascii=False) + '\n')
        temporary.replace(destination)
    except OSError as exc:
        raise AgentError('无法保存 GPT 来源选择，请检查配置目录权限。') from exc
    finally:
        temporary.unlink(missing_ok=True)
    return source_status(path)
