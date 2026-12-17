"""Read local Codex source files without importing or running the desktop switcher."""
from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from .agent_client import tomllib

PREFIX = 'profile:'
ACTOR = 'x-openai-actor-authorization'
OFFICIAL = 'https://api.openai.com/v1'
NAMES = {'chatgpt': 'ChatGPT 账号', 'api': 'OpenAI API', 'bridge': 'Bridge API', 'proxy': 'OpenAI Proxy'}


@dataclass(frozen=True)
class Profile:
    model: str
    url: str = field(repr=False)
    key: str = field(repr=False)
    headers: dict = field(repr=False)
    effort: str | None = None


def directory():
    return Path(os.environ.get('JEV_CODEX_PROFILES', '~/codex/profiles')).expanduser()


def is_chatgpt(identifier):
    return isinstance(identifier, str) and identifier.split(':')[:2] == ['profile', 'chatgpt']


def _read(path):
    try:
        return tomllib.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        raise ValueError('无法读取 Codex 来源文件，请检查 TOML 和文件权限。') from None


def choices(*, cli=False):
    results = {}
    for path in sorted(directory().glob('*.toml')):
        name = path.stem
        if name == 'template' or not re.fullmatch('[a-z][a-z0-9_-]*', name):
            continue
        if name == 'bridge':
            try:
                groups = _read(path).get('keys')
            except ValueError:
                continue
            if isinstance(groups, dict):
                for group in groups:
                    if re.fullmatch('[A-Za-z0-9_-]{1,40}', group) and not group.startswith('sk-'):
                        results[PREFIX + 'bridge:' + group] = NAMES[name] + ' · ' + group
                continue
        if name == 'chatgpt':
            if cli:
                for alias in chatgpt_accounts():
                    identifier = PREFIX + name + (':' + alias if alias != 'default' else '')
                    results[identifier] = NAMES[name] + ' · ' + alias
        else:
            results[PREFIX + name] = NAMES.get(name, name)
    return results


def _login(path):
    try:
        raw = path.read_bytes()
        data = json.loads(raw)
        if (isinstance(data, dict) and data.get('auth_mode', 'chatgpt') == 'chatgpt'
                and isinstance(data.get('tokens'), dict) and data['tokens'].get('access_token')
                and not data.get('OPENAI_API_KEY')):
            return raw
    except (ValueError, OSError):
        pass
    return None


def _identity(raw):
    tokens = json.loads(raw)['tokens']
    try:
        payload = tokens['id_token'].split('.')[1]
        subject = json.loads(base64.urlsafe_b64decode(payload + '==='))['sub']
    except (IndexError, KeyError, TypeError, ValueError):
        subject = None
    return tokens.get('account_id'), subject


def chatgpt_accounts():
    home = Path(os.getenv('CODEX_HOME', '~/.codex')).expanduser()
    store = home / 'auth-switch'
    paths = {}
    if (store / 'chatgpt.json').exists():
        paths['default'] = store / 'chatgpt.json'
    for path in sorted(store.glob('chatgpt.*.json')):
        alias = path.name[8:-5]
        if re.fullmatch('[A-Za-z0-9_-]{1,40}', alias) and not alias.startswith('sk-') and alias != 'default':
            paths[alias] = path
    live = home / 'auth.json'
    raw = _login(live)
    if raw:
        identity = _identity(raw)
        for alias, path in paths.items():
            saved = _login(path)
            if saved and (saved == raw or (any(identity) and _identity(saved) == identity)):
                paths[alias] = live
                break
        else:
            if not paths:
                paths['default'] = live
    return paths


def chatgpt_auth(alias='default'):
    path = chatgpt_accounts().get(alias)
    raw = _login(path) if path else None
    if not raw:
        raise ValueError('所选 ChatGPT 账号不可用，请在 Codex 来源管理器中重新登录。')
    return path, raw


def current_source():
    """Resolve codex-switch's shared provider to a profile, never to an unrelated CLI login."""
    home = Path(os.getenv('CODEX_HOME', '~/.codex')).expanduser()
    config = _read(home / 'config.toml') if (home / 'config.toml').exists() else {}
    if config.get('model_provider') != 'OpenAI':
        return None
    provider = config.get('model_providers', {}).get('OpenAI', {})
    live = home / 'auth.json'
    if provider.get('requires_openai_auth') is False:
        for identifier in choices():
            try:
                profile = read_profile(identifier)
            except ValueError:
                continue
            if (profile.url == provider.get('base_url') and profile.key == provider.get('experimental_bearer_token')
                    and profile.headers == provider.get('http_headers', {})):
                return identifier
    elif (provider.get('requires_openai_auth') and not provider.get('base_url')
          and not config.get('openai_base_url') and not config.get('chatgpt_base_url')):
        for alias, path in chatgpt_accounts().items():
            if path == live:
                return PREFIX + 'chatgpt' + (':' + alias if alias != 'default' else '')
        try:
            login = json.loads(live.read_bytes())
        except (OSError, ValueError):
            login = None
        if isinstance(login, dict) and login.get('OPENAI_API_KEY') and not login.get('tokens'):
            if login['OPENAI_API_KEY'] == read_profile(PREFIX + 'api').key:
                return PREFIX + 'api'
    raise ValueError('无法匹配 codex-switch 当前来源，请重新应用配置或明确选择来源。')


def read_profile(identifier, *, cli=False):
    if identifier not in choices(cli=cli):
        raise ValueError('Codex 来源或密钥组不存在，请刷新选择。')
    name, _, group = identifier[len(PREFIX):].partition(':')
    data = _read(directory() / (name + '.toml'))
    template = directory() / 'template.toml'
    common = _read(template) if template.is_file() else {}
    model = data.get('model', common.get('model'))
    effort = data.get('model_reasoning_effort', common.get('model_reasoning_effort'))
    if not isinstance(model, str) or not model.strip() or (effort is not None and not isinstance(effort, str)):
        raise ValueError('Codex 模型或推理强度配置异常。')
    if name == 'chatgpt':
        chatgpt_auth(group or "default")
        return Profile(model, '', '', {}, effort)
    url = data.get('url')
    if not isinstance(url, str) or (name == 'api' and url != OFFICIAL):
        raise ValueError('Codex 来源地址无效。')
    try:
        parts = urlsplit(url)
        if (parts.scheme != 'https' or not parts.hostname or parts.username is not None
                or parts.query or parts.fragment or any(c.isspace() for c in url)):
            raise ValueError
        _ = parts.port
    except ValueError:
        raise ValueError('Codex 来源需要有效的 HTTPS 地址。') from None
    entry = data.get('keys', {}).get(group) if group and isinstance(data.get('keys'), dict) else data
    if not isinstance(entry, dict) or (group and entry is data):
        raise ValueError('Bridge 密钥组配置无效。')
    key = entry.get('api_key')
    headers = {ACTOR: entry.get('actor_key')} if group else data.get('http_headers', {})
    if (not isinstance(key, str) or not key or not key.isascii() or not key.isprintable() or ' ' in key
            or not isinstance(headers, dict) or (name == 'api' and headers)
            or any(not re.fullmatch('[a-zA-Z0-9_-]+', k) or k.lower() in ('host', 'authorization')
                   or not isinstance(v, str) or not v.strip() or not v.isascii() or not v.isprintable()
                   for k, v in headers.items())):
        raise ValueError('Codex 来源密钥或请求头不完整。')
    return Profile(model, url, key, headers, effort)
