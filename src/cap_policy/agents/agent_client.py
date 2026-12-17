"""Shared relay transport; credentials never enter public metadata or logs."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
from contextlib import aclosing, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from cap_policy import PROJECT_ROOT
from cap_policy.agents.model_catalog import (
    effort_values,
    output_token_limit,
    read_catalog,
    valid_effort,
)
from cap_policy.agents.transport_timing import TransportTiming
from cap_policy.agents.usage import token_usage
from cap_policy.agents.web_search import MAX_SEARCH_CALLS, WebSearch, function_tool

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

MODEL_PROVIDERS = ('gpt', 'deepseek')
MODEL_ROLES = ('planner', 'code_agent', 'verifier_spec', 'verifier', 'recovery')
MODEL_REQUEST_ATTEMPTS = 10
MODEL_TIMEOUT_ATTEMPTS = MODEL_REQUEST_ATTEMPTS
MODEL_SERVICE_RETRY_DELAYS = tuple(min(2 ** attempt, 8)
                                   for attempt in range(MODEL_REQUEST_ATTEMPTS - 1))
# Connection failures are safe to retry, but retrying them back-to-back can
# turn a short relay outage into ten failed requests in under two seconds.
MODEL_NETWORK_RETRY_DELAYS = tuple(min(0.5 * 2 ** attempt, 8)
                                   for attempt in range(MODEL_REQUEST_ATTEMPTS - 1))
TRANSIENT_UPSTREAM_CODES = frozenset({'upstream_stream_read_error', 'upstream_http2_stream_error'})
# Stream deltas, tool events and encrypted reasoning can greatly exceed the
# final answer. Bound transport and individual payloads separately, in bytes.
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_STREAM_BYTES = 128 * 1024 * 1024
RESPONSE_CHUNK_BYTES = 64 * 1024
MODEL_FALLBACKS = {'verifier_spec': 'verifier', 'recovery': 'code_agent'}
_REQUEST_PROGRESS = ContextVar('model_request_progress', default=None)
_TRANSPORT_TIMING = ContextVar('model_transport_timing', default=None)


def _request_progress(kind, **details):
    observer = _REQUEST_PROGRESS.get()
    if observer is not None:
        observer(kind, **details)


def agents_config_path(provider: str | None = None):
    """Resolve one provider profile; its model/effort selections live beside it."""
    if provider is None and os.environ.get('CAP_AGENTS_CONFIG'):
        return Path(os.environ['CAP_AGENTS_CONFIG']).expanduser()
    provider = provider or os.environ.get('CAP_MODEL_PROVIDER', 'gpt')
    if provider not in MODEL_PROVIDERS:
        raise AgentError('模型提供商应为 gpt 或 deepseek。')
    directory = PROJECT_ROOT / 'config' / provider
    local_profile = directory / 'agents.local.toml'
    if provider == 'gpt' and local_profile.is_file():
        return local_profile
    return directory / 'agents.toml'


def read_model_selections(config_path):
    path = Path(config_path).parent / 'agent-models.json'
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text())
        if isinstance(value, dict):
            value.pop('observation', None)  # Retired role in pre-migration settings.
        if not isinstance(value, dict) or any(
            role not in MODEL_ROLES or not valid_model_id(model) for role, model in value.items()
        ):
            raise ValueError('Invalid model selections')
        return value
    except (OSError, ValueError, TypeError) as exc:
        raise AgentError('无法读取 agent-models.json 中的模型选择。') from exc


def read_effort_selections(config_path):
    path = Path(config_path).parent / 'agent-efforts.json'
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text())
        if isinstance(value, dict):
            value.pop('observation', None)  # Retired role in pre-migration settings.
        if not isinstance(value, dict) or any(
            role not in MODEL_ROLES or not valid_effort(effort)
            for role, effort in value.items()
        ):
            raise ValueError('Invalid effort selections')
        return value
    except (OSError, ValueError, TypeError) as exc:
        raise AgentError('无法读取 agent-efforts.json 中的推理强度选择。') from exc


def valid_model_id(model):
    return (isinstance(model, str) and 0 < len(model) <= 200
            and model == model.strip() and not any(ord(char) < 32 for char in model))


class AgentError(RuntimeError):
    """Public error; upstream details must be bounded and credential-redacted."""


class ModelResponseError(AgentError):
    """An incomplete completion with safe diagnostics, never generated text."""

    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


def _response_size_error(kind, received, limit):
    return ModelResponseError(
        f'模型{kind}超过客户端接收上限（{limit // (1024 * 1024)} MiB）；'
        '这是传输大小限制，请查看响应诊断。',
        {'finish_reason': 'response_size_limit', 'response_kind': kind,
         'received_bytes': received, 'limit_bytes': limit})


async def _response_chunks(response, *, limit, kind):
    received = 0
    async for chunk in response.aiter_bytes():
        _request_progress('body', bytes_received=len(chunk))
        received += len(chunk)
        if received > limit:
            raise _response_size_error(kind, received, limit)
        for start in range(0, len(chunk), RESPONSE_CHUNK_BYTES):
            yield chunk[start:start + RESPONSE_CHUNK_BYTES]


async def _finish_pooled_stream(chunks):
    # httpcore can reuse the connection only after it sees HTTP end-of-body.
    # A relay may send [DONE] after the terminal answer, or leave SSE open.
    async def drain_trailer():
        size = 0
        async for chunk in chunks:
            size += len(chunk)
            if size > 8192:
                break

    try:
        await asyncio.wait_for(drain_trailer(), timeout=.05)
    except (asyncio.TimeoutError, httpx.HTTPError, ModelResponseError):
        pass  # Discard this socket; its validated terminal answer is already complete.


async def _sse_payloads(chunks):
    """Discard processed deltas, retaining at most one bounded SSE event."""
    pending, data = bytearray(), bytearray()

    def payload(line):
        if line.endswith(b'\r'):
            line = line[:-1]
        if not line:
            if not data:
                return None
            value = bytes(data[:-1]).decode('utf-8')
            data.clear()
            return value
        if line.startswith(b'data:'):
            value = line[5:]
            if value.startswith(b' '):
                value = value[1:]
            size = len(data) + len(value) + 1
            if size > MAX_RESPONSE_BYTES:
                raise _response_size_error('流式事件', size, MAX_RESPONSE_BYTES)
            data.extend(value)
            data.append(10)
        return None

    async for chunk in chunks:
        pending.extend(chunk)
        start = 0
        while (end := pending.find(b'\n', start)) >= 0:
            if end - start > MAX_RESPONSE_BYTES:
                raise _response_size_error('流式事件', end - start, MAX_RESPONSE_BYTES)
            value = payload(pending[start:end])
            start = end + 1
            if value is not None:
                yield value
        if start:
            del pending[:start]
        if len(pending) > MAX_RESPONSE_BYTES:
            raise _response_size_error('流式事件', len(pending), MAX_RESPONSE_BYTES)
    if pending:
        value = payload(pending)
        if value is not None:
            yield value
    value = payload(b'')
    if value is not None:
        yield value


class _RetryableModelError(ModelResponseError):
    """An explicitly failed model service request; safe to retry, unlike a slow reply."""


class _HostedToolError(AgentError):
    """A relay rejected hosted tools; its raw diagnostic stays private."""


def _check_hosted_tool_error(value, *, depth=0):
    # Only inspect error envelopes, not generated text or task content.
    if isinstance(value, str):
        message = value.lower()
        if ('hosted tool' in message and 'requires authorization and metering' in message
                and 'not supported by rustponsesapi' in message):
            raise _HostedToolError('当前中转站不支持原生托管搜索，无法完成本次模型响应。')
    elif isinstance(value, dict) and depth < 4:
        for key in ('error', 'response', 'message', 'detail'):
            _check_hosted_tool_error(value.get(key), depth=depth + 1)


@dataclass(frozen=True)
class AgentConfig:
    base_url: str = field(repr=False)
    api_key: str = field(repr=False)
    model: str
    wire_api: str = "responses"
    supports_images: bool = True
    timeout_seconds: float | None = None
    max_output_tokens: int | None = None
    reasoning_effort: str | None = None
    trust_env: bool = False
    enabled: bool = True
    proxy: str | None = field(default=None, repr=False)
    headers: dict[str, str] = field(default_factory=dict, repr=False)
    specification_model: str | None = None
    specification_reasoning_effort: str | None = None
    reasoning_adapter: str | None = None
    specification_reasoning_adapter: str | None = None
    web_search_mode: str = "off"
    api_source: str | None = None

    @property
    def via_codex(self):
        from .codex_profiles import is_chatgpt

        return is_chatgpt(self.api_source)

    def secret_values(self) -> tuple[str, ...]:
        """Known credential strings to reject/redact if reflected by a provider."""
        values = {self.api_key} if self.api_key else set()
        for name, value in self.headers.items():
            if value and any(marker in name.lower() for marker in
                             ("auth", "token", "key", "secret", "credential")):
                values.add(value)
                scheme, separator, credential = value.partition(" ")
                if separator and scheme.lower() in {"bearer", "basic"} and credential.strip():
                    values.add(credential.strip())
        # Redact complete header values before their contained bearer tokens.
        return tuple(sorted(values, key=lambda value: (-len(value), value)))

    def redact(self, text: str) -> str:
        """Remove known credential values without exposing config or header names."""
        for secret in self.secret_values():
            text = text.replace(secret, "[redacted]")
        return text

    def public(self):
        return {"model": self.model, "wire_api": self.wire_api,
                "supports_images": self.supports_images, "enabled": self.enabled,
                "timeout_seconds": self.timeout_seconds, "max_output_tokens": self.max_output_tokens,
                "specification_model": self.specification_model,
                "reasoning_effort": self.reasoning_effort,
                "specification_reasoning_effort": self.specification_reasoning_effort,
                "web_search": self.web_search_mode, "api_source": self.api_source}


def load_config(role="planner", *, path: Path | None = None, codex_dir: Path | None = None,
                model_selections=None, effort_selections=None,
                model_overrides=None, effort_overrides=None, api_source=None):
    from cap_policy.agents.gpt_source import resolve_connection
    from cap_policy.agents.codex_profiles import is_chatgpt

    try:
        config_path = Path(path or agents_config_path()).expanduser()
        document = tomllib.loads(config_path.read_text())
        if role not in MODEL_ROLES:
            raise AgentError('未知的 Agent 角色。')
        connection, source = resolve_connection(config_path, document['connection'], override=api_source)
        fallback = MODEL_FALLBACKS.get(role)
        role_config = {**document.get(fallback, {}), **document.get(role, {})} if fallback else document[role]
        selections = read_model_selections(config_path) if model_selections is None else model_selections
        efforts = read_effort_selections(config_path) if effort_selections is None else effort_selections
        try:
            catalog = read_catalog(config_path, document)
        except ValueError as exc:
            raise AgentError('无法读取模型目录 models.json，请检查模型和推理强度定义。') from exc
        codex = codex_dir or Path.home()/'.codex'
        provider, codex_config = {}, {}
        inherited = connection.get('source', 'direct') == 'codex'
        if inherited:
            codex_config = tomllib.loads((codex/'config.toml').read_text())
            provider = codex_config['model_providers'][codex_config['model_provider']]
        profile = connection['profile'] if source and source.startswith('profile:') else None
        allow_override = source != 'openai' and not profile and connection.get('allow_base_url_override', True)
        base = ((os.environ.get('CAP_AGENT_BASE_URL') if allow_override else None)
                or connection.get('base_url') or provider.get('base_url'))
        def selected_model(name):
            selected = ((model_overrides or {}).get(name)
                        or os.environ.get('CAP_' + name.upper() + '_MODEL')
                        or (profile.model if is_chatgpt(source) else None)
                        or selections.get(name) or document.get(name, {}).get('model'))
            if not selected and name in MODEL_FALLBACKS:
                selected = selected_model(MODEL_FALLBACKS[name])
            return selected or connection.get('model') or codex_config.get('model')

        def selected_effort(name):
            selected = ((effort_overrides or {}).get(name)
                        or os.environ.get('CAP_' + name.upper() + '_REASONING_EFFORT')
                        or efforts.get(name) or document.get(name, {}).get('reasoning_effort'))
            if selected is None and name in MODEL_FALLBACKS:
                selected = selected_effort(MODEL_FALLBACKS[name])
            return selected if selected is not None else codex_config.get('model_reasoning_effort')

        def model_entry(name):
            if catalog is None:
                return None
            entry = catalog.get(selected_model(name))
            if entry is None:
                raise AgentError('所选模型不在当前提供商的 models.json 中，请更新模型目录。')
            return entry

        def effective_effort(name):
            value = selected_effort(name)
            entry = model_entry(name)
            if entry is None:
                return value
            if value in effort_values(entry):
                return value
            if (effort_overrides or {}).get(name) is not None:
                raise AgentError('所选推理强度不适用于当前模型。')
            if os.environ.get('CAP_' + name.upper() + '_REASONING_EFFORT'):
                raise AgentError('环境变量中的推理强度不适用于当前模型。')
            # A newly selected model can have a different set of levels than
            # a saved choice or the role's default. Use its documented default.
            return entry['default_reasoning_level']

        model = selected_model(role)
        entry = model_entry(role)
        api = connection.get('wire_api', provider.get('wire_api', 'responses'))
        adapter = entry['reasoning_adapter'] if entry else None
        spec_adapter = ((model_entry('verifier_spec') or {}).get('reasoning_adapter')
                        if role == 'verifier' else None)
        if any(value and (value == 'responses') != (api == 'responses')
               for value in (adapter, spec_adapter)):
            raise AgentError('models.json 中的推理参数格式与当前接口类型不匹配。')
        # Provider credentials and static headers are scoped to its complete
        # configured destination, including the API path. An explicit target
        # override requires its own explicit application credential.
        provider_base = provider.get('base_url')
        same_destination = (inherited and isinstance(base, str) and isinstance(provider_base, str)
                            and base.rstrip('/') == provider_base.rstrip('/'))
        key = profile.key if profile else os.environ.get(connection.get('api_key_env', 'CAP_AGENT_API_KEY'), '')
        # Local key files belong to the configured destination, like Codex tokens.
        # A base URL override must supply a separate explicit environment key.
        configured_base = connection.get('base_url')
        same_file_destination = (isinstance(base, str) and isinstance(configured_base, str)
                                 and base.rstrip('/') == configured_base.rstrip('/'))
        if not key and connection.get('api_key_file') and same_file_destination:
            key_file = connection['api_key_file']
            if not isinstance(key_file, str):
                raise AgentError('api_key_file 应为密钥文件路径。')
            key_path = Path(key_file).expanduser()
            if not key_path.is_absolute():
                key_path = config_path.parent / key_path
            try:
                key = key_path.read_text(encoding='utf-8-sig').strip()
            except OSError as exc:
                if source == 'openai':
                    raise AgentError('请设置 OPENAI_API_KEY，或在 config/gpt/openai-apikey.txt 中填写官方 API 密钥。') from exc
                raise AgentError('无法读取 API key 文件，请检查当前提供商目录中的 apikey.txt。') from exc
            if not key or any(character.isspace() for character in key):
                raise AgentError('API key 文件应只包含一行有效密钥。')
        headers = dict(profile.headers) if profile else {}
        if same_destination:
            headers = provider.get('http_headers', {})
            if (not isinstance(headers, dict)
                    or any(not isinstance(name, str) or not name or not isinstance(value, str)
                           or any(character in name + value for character in '\r\n')
                           for name, value in headers.items())):
                raise AgentError('Codex 中转站静态请求头配置无效。')
            headers = dict(headers)
            if not key and provider.get('env_key'):
                key = os.environ.get(provider['env_key'], '')
            if not key:
                key = provider.get('experimental_bearer_token', '')
            if not key and provider.get('requires_openai_auth'):
                key = json.loads((codex/'auth.json').read_text()).get('OPENAI_API_KEY', '')
        if connection.get('headers_file') and same_file_destination:
            headers_file = connection['headers_file']
            if not isinstance(headers_file, str):
                raise AgentError('headers_file 应为请求头文件路径。')
            headers_path = Path(headers_file).expanduser()
            if not headers_path.is_absolute():
                headers_path = config_path.parent / headers_path
            try:
                file_headers = json.loads(headers_path.read_text(encoding='utf-8-sig'))
            except FileNotFoundError as exc:
                raise AgentError(
                    '请求头配置文件不存在：请在当前提供商目录中创建 headers_file 指定的文件'
                    '（默认 auth.json），填写中转站要求的请求头；无需额外请求头时填 {}。'
                ) from exc
            except OSError as exc:
                raise AgentError('无法读取当前提供商目录中的请求头配置文件，请检查文件权限。') from exc
            except ValueError as exc:
                raise AgentError('请求头配置文件不是有效的 UTF-8 JSON，请检查文件编码和 JSON 格式。') from exc
            if (not isinstance(file_headers, dict)
                    or any(not isinstance(name, str) or not name or not isinstance(value, str)
                           or any(character in name + value for character in '\r\n')
                           for name, value in file_headers.items())):
                raise AgentError('中转站静态请求头配置无效。')
            headers.update(file_headers)
        if is_chatgpt(source):
            # There is no HTTP destination or API key for an account login.
            base = key = ''
        elif (not isinstance(base, str) or not isinstance(model, str) or not model
              or not isinstance(key, str) or not key):
            raise AgentError('模型配置不完整：检查当前提供商的中转站地址、模型和 API key 文件/环境变量。')
        else:
            url = urlsplit(base)
            if url.scheme not in {'http','https'} or not url.hostname or url.username or url.password or url.query or url.fragment:
                raise AgentError('中转站 base_url 格式无效。')
        if api not in {'responses', 'chat'}:
            raise AgentError('目前支持 responses 或 chat 接口。')
        timeout = role_config.get('timeout_seconds')
        tokens = role_config.get('max_output_tokens')
        if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                                    or not 5 <= timeout <= 300):
            raise AgentError('timeout_seconds 应为 5–300；省略时不限制模型等待时间。')
        token_limit = output_token_limit(entry)
        if tokens is not None and (type(tokens) is not int or tokens < 1
                                   or token_limit is not None and tokens > token_limit):
            detail = f'，不能超过所选模型的服务上限 {token_limit}' if token_limit is not None else ''
            raise AgentError('max_output_tokens 应为正整数' + detail + '；省略时使用服务端默认预算。')
        search_mode = connection.get('web_search', 'off')
        if search_mode not in {'off', 'application', 'hosted'} or (search_mode == 'hosted' and api != 'responses'):
            raise AgentError('web_search 应为 application、hosted（Responses 接口）或 off。')
        proxy = os.environ.get(connection.get('proxy_env', ''), '') or None
        if proxy and urlsplit(proxy).scheme not in {'http', 'https'}:
            raise AgentError('proxy_env 需要指向 http/https 代理；不能使用未支持的 socks:// 写法。')
        return AgentConfig(base.rstrip('/'), key, model, api,
                           supports_images=(bool(role_config.get('supports_images', True))
                                            and (not entry or 'input_modalities' not in entry
                                                 or 'image' in entry['input_modalities'])),
                           timeout_seconds=timeout, max_output_tokens=tokens,
                           reasoning_effort=effective_effort(role),
                           trust_env=bool(connection.get('trust_env', False)),
                           enabled=bool(role_config.get('enabled', True)), proxy=proxy, headers=headers,
                           specification_model=selected_model('verifier_spec') if role == 'verifier' else None,
                           specification_reasoning_effort=effective_effort('verifier_spec') if role == 'verifier' else None,
                           reasoning_adapter=adapter,
                           specification_reasoning_adapter=spec_adapter, web_search_mode=search_mode,
                           api_source=source)
    except AgentError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise AgentError('无法读取 Agent 配置；检查 config/<提供商>/agents.toml 和密钥配置。') from exc


class RelayClient:
    def __init__(self, config: AgentConfig, *, transport=None, search_client=None, response_observer=None,
                 timeout_mode='total', stream_observer=None, reuse_connections=False):
        if timeout_mode not in {'total', 'idle'}:
            raise ValueError("timeout_mode must be 'total' or 'idle'")
        self.config, self.transport = config, transport
        self.timeout_mode = timeout_mode
        self.stream_observer = stream_observer
        self.response_observer = response_observer
        self._reuse_connections = reuse_connections
        self._http = None
        self.search_client = search_client or WebSearch(proxy=config.proxy, trust_env=config.trust_env)

    def _observe_response(self, response, body, *, phase):
        if self.response_observer is not None:
            self.response_observer({"http_status": response.status_code,
                "content_type": response.headers.get("content-type"),
                "request_id": response.headers.get("x-request-id"), "phase": phase,
                "body": self.config.redact(body)})

    async def list_models(self):
        """Query the configured provider with the same credential boundary as generation."""
        c = self.config
        if c.via_codex:
            return [c.model]
        headers = httpx.Headers(c.headers)
        headers['Authorization'] = 'Bearer ' + c.api_key
        try:
            async with httpx.AsyncClient(timeout=10, trust_env=c.trust_env, proxy=c.proxy,
                                         transport=self.transport, follow_redirects=False) as client, \
                    client.stream('GET', c.base_url + '/models', headers=headers) as response:
                if response.status_code != 200:
                    raise AgentError(f'模型列表返回 HTTP {response.status_code}；可在 agents.toml 配置 models.available。')
                chunks = bytearray()
                async for chunk in response.aiter_bytes():
                    chunks.extend(chunk)
                    if len(chunks) > 1_000_000:
                        raise AgentError('中转站模型列表超过长度限制。')
                data = json.loads(chunks)['data']
                if not isinstance(data, list):
                    raise TypeError('Invalid model list')
                models = sorted({item['id'] for item in data if isinstance(item, dict)
                                 and valid_model_id(item.get('id'))
                                 and not any(secret in item['id'] for secret in c.secret_values())})
                if not models:
                    raise AgentError('中转站没有返回可选模型。')
                return models
        except AgentError:
            raise
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise AgentError('无法获取中转站模型列表；可在 agents.toml 配置 models.available。') from exc

    async def generate(self, system: str, user: str, images: list[bytes], *, on_timeout=None, on_request=None,
                       output_schema=None, json_mode=False) -> dict:
        c = self.config
        if output_schema is not None and json_mode:
            raise AgentError('JSON 模式与严格 Schema 模式不能同时启用。')
        urls = ['data:image/jpeg;base64,'+base64.b64encode(image).decode() for image in images] if c.supports_images and not c.via_codex else []
        if c.wire_api == 'responses':
            content = [{'type': 'input_text', 'text': user}]
            content += [{'type': 'input_image', 'image_url': url} for url in urls]
            body = {'model': c.model, 'instructions': system,
                    'input': [{'role': 'user', 'content': content}],
                    'stream': True, 'store': False,
                    'tools': [], 'tool_choice': 'none'}
            if c.reasoning_effort:
                body['reasoning'] = {'effort': c.reasoning_effort}
            endpoint = '/responses'
        else:
            content = [{'type': 'text', 'text': user}]
            content += [{'type': 'image_url', 'image_url': {'url': url}} for url in urls]
            body = {'model': c.model, 'messages': [{'role': 'system', 'content': system},
                    {'role': 'user', 'content': content}], 'stream': False}
            if c.reasoning_effort:
                if c.reasoning_adapter == 'deepseek_chat':
                    body['thinking'] = {'type': 'disabled' if c.reasoning_effort == 'none' else 'enabled'}
                    if c.reasoning_effort != 'none':
                        body['reasoning_effort'] = c.reasoning_effort
                else:
                    body['reasoning_effort'] = c.reasoning_effort
            endpoint = '/chat/completions'
        if c.max_output_tokens is not None:
            body['max_output_tokens' if c.wire_api == 'responses' else 'max_tokens'] = c.max_output_tokens
        if output_schema is not None:
            format_spec = {'name': 'agent_output', 'strict': True, 'schema': output_schema}
            if c.wire_api == 'responses':
                body['text'] = {'format': {'type': 'json_schema', **format_spec}}
            else:
                body['response_format'] = {'type': 'json_schema', 'json_schema': format_spec}
        elif json_mode:
            if c.wire_api == 'responses':
                body['text'] = {'format': {'type': 'json_object'}}
            else:
                body['response_format'] = {'type': 'json_object'}
        if c.web_search_mode == 'application':
            body.update(tools=[function_tool(c.wire_api)], tool_choice='auto')
        elif c.web_search_mode == 'hosted':
            body.update(tools=[{'type': 'web_search'}], tool_choice='auto')
        if c.wire_api == 'responses' and c.web_search_mode != 'off':
            body['include'] = ['reasoning.encrypted_content']
        hosted_tool_retried = False
        searches, usage = [], {}

        request_number = 0
        attempt = 1

        async def request_once():
            nonlocal request_number
            if request_number >= MODEL_REQUEST_ATTEMPTS:
                raise ModelResponseError(
                    f'同一逻辑模型调用已达到 {MODEL_REQUEST_ATTEMPTS} 次请求上限，未收到完整结果。',
                    {'finish_reason': 'request_limit', 'attempts': attempt,
                     'request_attempts': request_number})
            request_number += 1
            started = time.monotonic()
            event = {'request_number': request_number, 'attempt': attempt, 'model': c.model,
                     'max_attempts': MODEL_TIMEOUT_ATTEMPTS,
                     'started_at': datetime.now(timezone.utc).isoformat()}
            if on_request:
                on_request({**event, 'status': 'started'})
            status, diagnostic = 'succeeded', {}
            progress = {'timeout_mode': self.timeout_mode, 'received_bytes': 0, 'stream_events': 0}
            last_activity = started

            def activity(kind, **details):
                nonlocal last_activity
                last_activity = time.monotonic()
                elapsed = round(last_activity - started, 3)
                progress['last_activity_seconds'] = elapsed
                if kind == 'headers':
                    progress.update(details, headers_seconds=elapsed)
                elif kind == 'body':
                    progress.setdefault('first_byte_seconds', elapsed)
                    progress['received_bytes'] += details['bytes_received']
                elif kind == 'event':
                    progress['stream_events'] += 1
                    event_type = details['event_type']
                    progress['last_event_type'] = event_type
                    if event_type.startswith('response.'):
                        progress.setdefault('first_model_event_seconds', elapsed)
                    if details.get('substantive_text_delta'):
                        progress.setdefault('first_text_delta_seconds', elapsed)

            async def dispatch():
                if not c.via_codex:
                    return await self._request(endpoint, body)
                from .codex_cli import complete

                reply = await complete(c, system, user, images if c.supports_images else [], output_schema, json_mode)
                if self.response_observer:
                    self.response_observer({'phase': 'json_response', 'transport': 'codex_cli',
                                            'body': json.dumps(reply, ensure_ascii=False)})
                return reply

            async def idle_bounded_request():
                job = asyncio.create_task(dispatch())
                try:
                    while not job.done():
                        remaining = c.timeout_seconds - (time.monotonic() - last_activity)
                        if remaining <= 0:
                            raise asyncio.TimeoutError
                        await asyncio.wait({job}, timeout=remaining)
                    return await job
                finally:
                    if not job.done():
                        job.cancel()
                    await asyncio.gather(job, return_exceptions=True)

            transport = TransportTiming(started)
            transport_token = _TRANSPORT_TIMING.set(transport)
            token = _REQUEST_PROGRESS.set(activity)
            try:
                if self.timeout_mode == 'idle' and c.timeout_seconds is not None:
                    response = await idle_bounded_request()
                else:
                    response = await dispatch()
                diagnostic = {'usage': token_usage(response.get('usage'))}
                return response
            except asyncio.CancelledError:
                status = 'cancelled'
                raise
            except asyncio.TimeoutError:
                status = 'cancelled'
                diagnostic = {'error_type': 'TimeoutError', 'timeout_kind': self.timeout_mode}
                raise
            except ModelResponseError as exc:
                status, diagnostic = 'failed', dict(exc.diagnostics)
                if isinstance(exc, _RetryableModelError):
                    diagnostic['transport_failure'] = True
                raise
            except (httpx.NetworkError, httpx.RemoteProtocolError) as exc:
                # Keep the exception detail bounded and redacted so the trace
                # explains the failure without exposing credentials or URLs.
                status = 'failed'
                diagnostic = {'error_type': type(exc).__name__, 'transport_failure': True}
                detail = self._safe_error_detail(str(exc), 320)
                if detail:
                    diagnostic['error_detail'] = detail
                raise
            except Exception as exc:
                # HTTP exception strings may contain URLs/credentials; record only the class.
                status, diagnostic = 'failed', {'error_type': type(exc).__name__}
                raise
            finally:
                _REQUEST_PROGRESS.reset(token)
                _TRANSPORT_TIMING.reset(transport_token)
                progress['idle_seconds'] = round(time.monotonic() - last_activity, 3)
                progress['transport_spans'] = transport.spans
                if on_request:
                    on_request({**event, 'status': status,
                                'response': diagnostic, 'progress': progress,
                                'finished_at': datetime.now(timezone.utc).isoformat(),
                                'duration_s': round(time.monotonic() - started, 3)})

        async def request_with_search_fallback():
            nonlocal hosted_tool_retried
            try:
                return await request_once()
            except _HostedToolError:
                if hosted_tool_retried or c.web_search_mode == 'off':
                    raise
                hosted_tool_retried = True
                body.update(tools=[function_tool(c.wire_api)], tool_choice='auto')
                await asyncio.sleep(0)  # A user cancellation must stop the retry.
                return await request_once()

        async def continue_generation():
            while True:
                response = await request_with_search_fallback()
                for key, value in response.get('usage', {}).items():
                    if type(value) is int and value >= 0:
                        usage[key] = usage.get(key, 0) + value
                calls = response.get('_tool_calls')
                if not calls:
                    if searches:
                        response.update(usage=dict(usage), web_searches=list(searches))
                    return response
                if c.web_search_mode == 'off' or len(searches) >= MAX_SEARCH_CALLS:
                    raise AgentError('模型未在搜索完成后返回最终结果。')
                outputs = []
                for call in calls:
                    if len(searches) >= MAX_SEARCH_CALLS:
                        result = {'error': 'Search limit reached. Use the available results.', 'results': []}
                    else:
                        result = await self._search(call)
                        searches.append({'query': result.get('query'), 'results': result.get('results', []),
                                         'error': result.get('error')})
                    payload = json.dumps(result, ensure_ascii=False)
                    if c.wire_api == 'responses':
                        outputs.append({'type': 'function_call_output', 'call_id': call['id'], 'output': payload})
                    else:
                        outputs.append({'role': 'tool', 'tool_call_id': call['id'], 'content': payload})
                history = body['input'] if c.wire_api == 'responses' else body['messages']
                history.extend(response['_continuation'])
                history.extend(outputs)
                if len(searches) >= MAX_SEARCH_CALLS:
                    body['tool_choice'] = 'none'

        attempts = MODEL_REQUEST_ATTEMPTS
        for attempt in range(1, attempts + 1):
            await asyncio.sleep(0)  # Cancel before starting a repeated request.
            try:
                # The hosted-tool retry shares this attempt's deadline, so the
                # existing timeout count and outer verification budgets still hold.
                if c.timeout_seconds is None or self.timeout_mode == 'idle':
                    # Idle deadlines are enforced per wire request; active streams may keep thinking.
                    # Slow thinking is not a failure; only an explicit network/service error retries.
                    return await continue_generation()
                return await asyncio.wait_for(continue_generation(), timeout=c.timeout_seconds)
            except (asyncio.TimeoutError, httpx.TimeoutException):
                if c.timeout_seconds is None:
                    if attempt == attempts:
                        raise AgentError(f'模型请求连续 {attempts} 次出现网络等待错误，请检查网络或模型服务。') from None
                    continue
                if on_timeout:
                    on_timeout({'attempt': request_number, 'max_attempts': MODEL_REQUEST_ATTEMPTS,
                                'retrying': request_number < MODEL_REQUEST_ATTEMPTS,
                                'timeout_mode': self.timeout_mode})
                if request_number >= MODEL_REQUEST_ATTEMPTS:
                    raise AgentError(f'模型调用连续请求 {MODEL_REQUEST_ATTEMPTS} 次仍超时，请稍后重试或调整超时时间。') from None
            except (httpx.NetworkError, httpx.RemoteProtocolError) as exc:
                error_type = type(exc).__name__
                error_detail = self._safe_error_detail(str(exc), 320)
                if request_number >= MODEL_REQUEST_ATTEMPTS:
                    message = (f'模型请求连续 {MODEL_REQUEST_ATTEMPTS} 次连接失败或被中断；'
                               f'最后一次错误为 {error_type}')
                    if error_detail:
                        message += f': {error_detail}'
                    raise AgentError(message) from None
                await asyncio.sleep(MODEL_NETWORK_RETRY_DELAYS[request_number - 1])
            except _RetryableModelError as exc:
                if request_number >= MODEL_REQUEST_ATTEMPTS or attempt == attempts:
                    raise ModelResponseError(str(exc) + f' 已尝试 {request_number} 次，请稍后重试。',
                                             {**exc.diagnostics, 'attempts': request_number,
                                              'request_attempts': request_number}) from None
                await asyncio.sleep(MODEL_SERVICE_RETRY_DELAYS[attempt - 1])
            except ModelResponseError as exc:
                if exc.diagnostics['finish_reason'] not in {'insufficient_system_resource', 'aborted'}:
                    raise
                if request_number >= MODEL_REQUEST_ATTEMPTS or attempt == attempts:
                    raise ModelResponseError(f'模型服务连续 {request_number} 次中断生成；' + str(exc),
                                             {**exc.diagnostics, 'attempts': request_number,
                                              'request_attempts': request_number}) from None
            except httpx.HTTPError as exc:
                raise AgentError('无法连接中转站；检查网络和接口配置。本次未自动重试。') from exc
            except (ValueError, KeyError, TypeError) as exc:
                raise AgentError('中转站响应格式不兼容或不完整；本次未生成有效结果。') from exc
        raise AssertionError('Model timeout loop exhausted unexpectedly')

    def _request_session(self):
        # A waypoint run makes sequential requests on one loop. Reuse TCP/TLS
        # while keeping each independent request free of cookies from prior replies.
        if self._http is not None:
            self._http.cookies.clear()
            return nullcontext(self._http)
        c = self.config
        timeout = httpx.Timeout(c.timeout_seconds, connect=min(15, c.timeout_seconds)
                                if c.timeout_seconds is not None else None)
        options = ({"limits": httpx.Limits(max_keepalive_connections=1, keepalive_expiry=300.)}
                   if self._reuse_connections else {})
        client = httpx.AsyncClient(timeout=timeout, trust_env=c.trust_env, proxy=c.proxy,
                                   transport=self.transport, follow_redirects=False, **options)
        if self._reuse_connections:
            self._http = client
            return nullcontext(client)
        return client

    async def aclose(self):
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    async def _request(self, endpoint, body):
        c = self.config
        headers = httpx.Headers(c.headers)
        # Header names are case-insensitive; an explicit application credential
        # takes precedence over an inherited Authorization header.
        headers['Authorization'] = 'Bearer ' + c.api_key
        headers['Content-Type'] = 'application/json'
        transport = _TRANSPORT_TIMING.get()
        extensions = {'trace': transport.async_trace} if transport is not None else None
        async with self._request_session() as client, \
                client.stream('POST', c.base_url+endpoint, headers=headers, json=body,
                              extensions=extensions) as response:
            _request_progress('headers', http_status=response.status_code,
                              request_id=c.redact(response.headers.get('x-request-id', ''))[:200])
            if response.status_code != 200:
                diagnostic = bytearray()
                async for chunk in response.aiter_bytes():
                    _request_progress('body', bytes_received=len(chunk))
                    diagnostic.extend(chunk[:65_536 - len(diagnostic)])
                    if len(diagnostic) >= 65_536:
                        break
                self._observe_response(response, diagnostic.decode('utf-8', errors='replace'), phase='http_error')
                if c.wire_api == 'responses':
                    _check_hosted_tool_error(diagnostic.decode('utf-8', errors='replace'))
                try:
                    payload = json.loads(diagnostic)
                except (ValueError, UnicodeError):
                    payload = {}
                failure = self._responses_completion_error({
                    'status': 'failed',
                    'error': payload.get('error') if isinstance(payload, dict) else None,
                })
                failure.diagnostics['http_status'] = response.status_code
                message = f'中转站返回 HTTP {response.status_code}；' + str(failure)
                if failure.diagnostics['finish_reason'] == 'permission_denied':
                    raise ModelResponseError(message, failure.diagnostics)
                error = payload.get('error') if isinstance(payload, dict) else None
                if (response.status_code == 400 and isinstance(error, dict)
                        and error.get('type') == 'upstream_error'
                        and error.get('message') == 'Upstream request failed'):
                    raise _RetryableModelError(message, failure.diagnostics)
                if response.status_code in {408, 429} or 500 <= response.status_code <= 599:
                    raise _RetryableModelError(message, failure.diagnostics)
                raise ModelResponseError(message, failure.diagnostics)
            if 'text/event-stream' not in response.headers.get('content-type', ''):
                data = bytearray()
                async for chunk in _response_chunks(response, limit=MAX_RESPONSE_BYTES, kind='响应数据'):
                    data.extend(chunk)
                self._observe_response(response, data.decode('utf-8', errors='replace'), phase='json_response')
                return self._extract(json.loads(data))
            # Some relays omit output from the terminal envelope. Retain only
            # completed items, never deltas, and consume them only after success.
            completed_items, item_sizes = {}, {}
            chunks = _response_chunks(response, limit=MAX_STREAM_BYTES, kind='流式传输数据')
            async with aclosing(chunks), aclosing(_sse_payloads(chunks)) as events:
                async for raw in events:
                    if raw.strip() == '[DONE]':
                        break
                    try:
                        event = json.loads(raw)
                    except ValueError:
                        self._observe_response(response, raw, phase='invalid_sse_event')
                        raise
                    kind = event.get('type')
                    delta = event.get('delta')
                    _request_progress('event', event_type=c.redact(str(kind))[:160],
                                      substantive_text_delta=(kind == 'response.output_text.delta'
                                                              and isinstance(delta, str) and bool(delta.strip())))
                    if self.stream_observer is not None:
                        self.stream_observer({'event_type': kind,
                            'delta': c.redact(delta) if isinstance(delta, str) else None})
                    if kind == 'response.output_item.done':
                        index, item = event.get('output_index'), event.get('item')
                        if (type(index) is int and 0 <= index < 4096 and isinstance(item, dict)
                                and item.get('type') in {'message', 'function_call', 'reasoning'}
                                and item.get('status') in {None, 'completed'}):
                            size = len(json.dumps(item, ensure_ascii=False).encode('utf-8'))
                            received = sum(item_sizes.values()) - item_sizes.get(index, 0) + size
                            if received > MAX_RESPONSE_BYTES:
                                raise _response_size_error('完整输出项', received, MAX_RESPONSE_BYTES)
                            completed_items[index], item_sizes[index] = item, size
                    if kind in {'response.completed', 'response.failed', 'response.incomplete'}:
                        self._observe_response(response, raw, phase=kind)
                        final = event['response']
                        if (kind == 'response.completed' and final.get('status') == 'completed'
                                and final.get('output') in (None, []) and completed_items
                                and sorted(completed_items) == list(range(len(completed_items)))):
                            final = {**final, 'output': [completed_items[i] for i in sorted(completed_items)]}
                        result = self._extract(final)
                        if self._reuse_connections:
                            await _finish_pooled_stream(chunks)
                        return result
                    if kind == 'error':
                        if c.wire_api == 'responses':
                            _check_hosted_tool_error(event)
                        failure = {'status': 'failed', 'error': event.get('error', event)}
                        self._check_retryable_model_error(failure)
                        raise self._responses_completion_error(failure)
            raise _RetryableModelError('模型流提前结束，未收到完整响应。',
                                       {'finish_reason': 'failed', 'error_code': 'incomplete_stream',
                                        'error_message': 'Stream ended before a completed response.'})

    async def _search(self, call):
        if call['name'] != 'web_search':
            return {'error': 'Only the web_search function is available.', 'results': []}
        try:
            arguments = json.loads(call['arguments'])
            if not isinstance(arguments, dict) or set(arguments) != {'query'}:
                raise ValueError
            query = arguments['query']
            if not isinstance(query, str) or not 1 <= len(query.strip()) <= 400:
                raise ValueError
        except (TypeError, ValueError):
            return {'error': 'Invalid search arguments; supply a query string.', 'results': []}
        if any(secret in query for secret in self.config.secret_values()):
            return {'error': 'Search query contained credential material and was not sent.', 'results': []}
        result = await self.search_client.search(query)
        # Remove credential material even if a search provider reflects it.
        return json.loads(self.config.redact(json.dumps(result, ensure_ascii=False)))

    def _safe_error_detail(self, value, limit):
        if not isinstance(value, str):
            return None
        # Redact before truncating so a credential at the limit cannot leak a prefix.
        text = re.sub(r'[\x00-\x1f\x7f]', ' ', self.config.redact(value))
        text = ' '.join(text.split())
        return (text if len(text) <= limit else text[:limit - 1] + '…') or None

    def _check_retryable_model_error(self, response):
        if isinstance(response, dict) and isinstance(response.get('error'), dict):
            failure = self._responses_completion_error({'status': 'failed', **response})
            diagnostic = failure.diagnostics
            code = diagnostic.get('error_code')
            # Relay transport errors may arrive as HTTP 200 + response.failed.
            # Keep their original status/code; retry only explicit transient failures.
            upstream_interrupted = (diagnostic['finish_reason'] == 'failed' and (
                code in TRANSIENT_UPSTREAM_CODES or
                code == 'stream_error' and diagnostic.get('error_type') == 'gateway_error' or
                code == 'upstream_error' and
                diagnostic.get('error_message', '').lower().rstrip('.') in {
                    'service temporarily unavailable', 'service unavailable'}))
            if diagnostic['finish_reason'] == 'service_error' or upstream_interrupted:
                raise _RetryableModelError(str(failure), diagnostic)

    def _responses_completion_error(self, response):
        reasons = {
            'max_output_tokens': 'length', 'max_tokens': 'length',
            'context_length_exceeded': 'length',
            'content_filter': 'content_filter', 'content_policy_violation': 'content_filter',
            'insufficient_system_resource': 'insufficient_system_resource', 'aborted': 'aborted',
            'invalid_request_error': 'invalid_request', 'invalid_prompt': 'invalid_request',
            'invalid_api_key': 'authentication_error', 'permission_denied': 'permission_denied',
            'model_not_found': 'model_not_found', 'unsupported_model': 'model_not_found',
            'server_error': 'service_error', 'internal_error': 'service_error',
            'internal_server_error': 'service_error', 'service_unavailable': 'service_error',
            'rate_limit_exceeded': 'service_error',
        }
        details = response.get('incomplete_details')
        error = response.get('error')
        incomplete_reason = details.get('reason') if isinstance(details, dict) else None
        code = error.get('code') if isinstance(error, dict) else None
        error_type = error.get('type') if isinstance(error, dict) else None
        status = response.get('status')
        if not isinstance(status, str) or status not in {'incomplete', 'failed', 'cancelled'}:
            status = 'unknown'
        reason = next((reasons[value] for value in (incomplete_reason, code, error_type)
                       if isinstance(value, str) and value in reasons), None)
        error_message = error.get('message') if isinstance(error, dict) else None
        if ('upstream_error' in (code, error_type) and isinstance(error_message, str)
                and error_message.strip().casefold().startswith('upstream access forbidden')):
            reason = 'permission_denied'
        result = self._completion_error(response, reason or ('failed' if status == 'failed' else None))
        result.diagnostics['status'] = status
        if isinstance(details, dict):
            result.diagnostics['incomplete_reason'] = incomplete_reason if (
                isinstance(incomplete_reason, str) and incomplete_reason in reasons) else 'unknown'
        if isinstance(error, dict):
            for name in ('code', 'type', 'param', 'message'):
                value = self._safe_error_detail(error.get(name), 1024 if name == 'message' else 128)
                if name != 'message' and value and '[redacted]' in value:
                    value = 'unknown'
                if value:
                    result.diagnostics['error_' + name] = value
            result.diagnostics.setdefault('error_code', 'unknown')
        elif isinstance(error, str):
            value = self._safe_error_detail(error, 1024)
            if value:
                result.diagnostics['error_message'] = value
        public_details = [f'{name}={result.diagnostics[name]}'
                          for name in ('error_code', 'error_type', 'error_param', 'error_message')
                          if result.diagnostics.get(name) not in (None, 'unknown')]
        message = str(result)
        if public_details:
            message += ' 上游详情：' + '；'.join(public_details)
        return ModelResponseError(message, result.diagnostics)

    def _completion_error(self, response, reason):
        explanations = {
            'length': '模型达到输出或上下文长度上限，响应被截断',
            'content_filter': '模型响应被内容过滤或拒绝',
            'insufficient_system_resource': '模型服务资源不足，生成被中断',
            'aborted': '模型生成被服务端中断',
            'tool_calls': '模型未返回完整的工具调用数据',
            'failed': '模型服务返回生成失败',
            'service_error': '模型服务暂时不可用或繁忙',
            'invalid_request': '模型接口拒绝请求，请检查模型、输入和参数',
            'authentication_error': '模型接口认证失败，请检查当前提供商的认证配置',
            'permission_denied': '模型接口拒绝访问，请检查当前提供商的调用权限',
            'model_not_found': '模型接口不支持所选模型，请检查模型和中转站配置',
            'empty_output': '模型接口声明完成，但未返回最终文本或完整工具调用',
            'invalid_output_length': '模型最终文本超过客户端的 100000 字符限制',
        }
        reason = reason if isinstance(reason, str) and reason in explanations else 'unknown'
        usage = response.get('usage')
        usage = usage if isinstance(usage, dict) else {}
        counts = token_usage(usage)
        responses = self.config.wire_api == 'responses'
        details = usage.get('output_tokens_details' if responses else 'completion_tokens_details')
        if isinstance(details, dict) and type(details.get('reasoning_tokens')) is int and details['reasoning_tokens'] >= 0:
            counts['reasoning_tokens'] = details['reasoning_tokens']
        diagnostics = {'finish_reason': reason, 'max_output_tokens': self.config.max_output_tokens,
                       'usage': counts}
        message = explanations.get(reason, '模型接口返回未知或缺失的结束状态')
        message += f'（finish_reason={reason}）'
        if reason == 'length':
            if self.config.max_output_tokens is None:
                message += '；本次请求未设置项目输出上限，使用服务端默认预算'
            else:
                message += f'；请求输出上限为 {self.config.max_output_tokens} token'
            if ((responses and self.config.reasoning_effort not in {None, 'none'})
                    or self.config.reasoning_adapter == 'deepseek_chat' and self.config.reasoning_effort != 'none'):
                message += '，该预算包含思考与最终回答'
            output_count = counts.get('output_tokens' if responses else 'completion_tokens')
            if output_count is not None:
                message += f'，已生成 {output_count} token'
            if 'reasoning_tokens' in counts:
                message += f'（其中思考 {counts["reasoning_tokens"]} token）'
        message += '；未生成完整结果。'
        return ModelResponseError(message, diagnostics)

    def _extract(self, response):
        self._check_retryable_model_error(response)
        usage = token_usage(response.get('usage'))
        if self.config.wire_api == 'chat':
            if response.get('error') is not None:
                raise self._responses_completion_error({**response, 'status': 'failed'})
            choice = response['choices'][0]
            message = choice['message']
            if choice.get('finish_reason') == 'tool_calls' and message.get('tool_calls'):
                calls = [{'id': call['id'], 'name': call['function']['name'],
                          'arguments': call['function']['arguments']} for call in message['tool_calls']]
                # DeepSeek needs reasoning for tool continuation only; it is never final output.
                continuation = [{key: value for key, value in message.items()
                                 if key in {'role', 'content', 'tool_calls', 'reasoning_content'}}]
                continuation[0]['role'] = 'assistant'
                return {'_tool_calls': calls, '_continuation': continuation,
                        'usage': usage, 'model': self.config.model}
            if choice.get('finish_reason') != 'stop':
                raise self._completion_error(response, choice.get('finish_reason'))
            if message.get('refusal'):
                raise self._completion_error(response, 'content_filter')
            # Only the final answer is consumable output. Never fall back to reasoning_content.
            text = message.get('content')
            if self.config.reasoning_adapter == 'deepseek_chat' and (not isinstance(text, str) or not text.strip()):
                raise AgentError('DeepSeek 未返回有效的最终回答；思考过程不会作为输出使用。')
        else:
            if response.get('status') != 'completed':
                _check_hosted_tool_error(response)
                self._check_retryable_model_error(response)
                raise self._responses_completion_error(response)
            output = response.get('output', [])
            if any(part.get('type') == 'refusal' for item in output if item.get('type') == 'message'
                   for part in item.get('content', [])):
                raise self._completion_error(response, 'content_filter')
            calls = [{'id': item['call_id'], 'name': item['name'], 'arguments': item['arguments']}
                     for item in output if item.get('type') == 'function_call']
            if calls:
                continuation = [item for item in output if item.get('type') in
                                {'message', 'function_call', 'reasoning'}]
                return {'_tool_calls': calls, '_continuation': continuation,
                        'usage': usage, 'model': self.config.model}
            text = ''.join(part.get('text', '') for item in output
                           if item.get('type') == 'message' for part in item.get('content', [])
                           if part.get('type') == 'output_text')
        if not isinstance(text, str) or not text.strip():
            raise self._completion_error(response, 'empty_output')
        if len(text) > 100_000:
            raise self._completion_error(response, 'invalid_output_length')
        return {'text': text, 'usage': usage, 'model': self.config.model}
