"""Shared isolated Codex CLI sessions for robot control and structured model calls."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import tempfile

from . import codex_profiles
from .agent_client import AgentError
from .usage import token_usage


def binary():
    found = shutil.which(os.environ.get('JEV_CODEX_BIN', 'codex'))
    if found or 'JEV_CODEX_BIN' in os.environ:
        return found
    native = f'{platform.system().lower()}-{platform.machine().lower()}'
    paths = [p for root in ('.vscode', '.vscode-server')
             for p in (Path.home() / root / 'extensions').glob(f'openai.chatgpt-*/bin/{native}/codex')
             if p.is_file() and os.access(p, os.X_OK)]
    return str(max(paths, key=lambda p: p.stat().st_mtime)) if paths else None


@contextmanager
def cli_session(options, token):
    # Only the source ID enters the saved program. Keep credentials out of
    # arguments, reports and the robot's working directory.
    env = dict(os.environ)
    if token:
        env['JEV_ROBOT_MCP_TOKEN'] = token
    else:
        env.pop('JEV_ROBOT_MCP_TOKEN', None)
    source = options.get('codex_source') or codex_profiles.current_source()
    if not source:
        yield options, env
        return
    profile = codex_profiles.read_profile(source, cli=True)
    for key in ('OPENAI_API_KEY', 'CODEX_API_KEY', 'CODEX_ACCESS_TOKEN', 'OPENAI_BASE_URL',
                'OPENAI_ORG_ID', 'OPENAI_PROJECT_ID', 'CODEX_HOME', 'CODEX_PERSISTENT_APP_SERVER',
                'CHATGPT_BASE_URL', 'JEV_PROFILE_TOKEN', 'CAP_AGENT_API_KEY', 'CAP_AGENT_BASE_URL'):
        env.pop(key, None)
    env = {key: value for key, value in env.items() if not key.startswith('JEV_PROFILE_HEADER_')}
    with tempfile.TemporaryDirectory(prefix='jev-source-') as home:
        env['CODEX_HOME'] = home
        overrides = {'cli_auth_credentials_store': 'file'}
        auth = Path(home) / 'auth.json'
        chatgpt = source.split(':')[1] == 'chatgpt'
        if chatgpt:
            overrides.update(model_provider='openai', forced_login_method='chatgpt')
            alias = source.split(':')[2] if source.count(':') == 2 else 'default'
            original, raw = codex_profiles.chatgpt_auth(alias)
            auth.write_bytes(raw)
            auth.chmod(0o600)
        else:
            overrides.update(model_provider='jev')
            overrides.update({'model_providers.jev.name': 'Jev API',
                              'model_providers.jev.base_url': profile.url,
                              'model_providers.jev.wire_api': 'responses',
                              'model_providers.jev.env_key': 'JEV_PROFILE_TOKEN',
                              'model_providers.jev.requires_openai_auth': False})
            env['JEV_PROFILE_TOKEN'] = profile.key
            for i, (name, value) in enumerate(profile.headers.items()):
                variable = f'JEV_PROFILE_HEADER_{i}'
                env[variable] = value
                overrides[f'model_providers.jev.env_http_headers.{name}'] = variable
        try:
            yield dict(options, codex_source=source, gpt_model=profile.model, gpt_reasoning_effort=profile.effort,
                       _overrides=overrides), env
        finally:
            if chatgpt and auth.exists():
                # Preserve rotated OAuth tokens only if the original login is unchanged.
                updated = auth.read_bytes()
                if updated != raw and json.loads(updated).get('tokens'):
                    with tempfile.NamedTemporaryFile(dir=original.parent, delete=False) as tmp:
                        tmp.write(updated)
                    try:
                        if original.exists() and original.read_bytes() == raw:
                            os.replace(tmp.name, original)
                    finally:
                        Path(tmp.name).unlink(missing_ok=True)


def base_command(options):
    args = [binary(), 'exec', '--ignore-user-config', '--ephemeral', '--skip-git-repo-check',
            '--sandbox', 'read-only', '-c', 'approval_policy="never"', '-c', 'web_search="disabled"',
            '--json']
    for feature in ('shell_tool', 'unified_exec', 'plugins', 'apps', 'hooks', 'multi_agent',
                    'computer_use', 'browser_use', 'image_generation'):
        args.extend(['--disable', feature])
    for key, value in options.get('_overrides', {}).items():
        args.extend(['-c', key + '=' + json.dumps(value)])
    if options.get('gpt_model'):
        args.extend(['--model', options['gpt_model']])
    if options.get('gpt_reasoning_effort'):
        args.extend(['-c', 'model_reasoning_effort=' + json.dumps(options['gpt_reasoning_effort'])])
    return args


async def complete(config, system, user, images, schema, json_mode):
    """Request one final answer without attaching the robot MCP server."""
    source = config.api_source
    if not codex_profiles.is_chatgpt(source):
        raise AgentError('需要指定 ChatGPT 账号。')
    try:
        with (tempfile.TemporaryDirectory(prefix='jev-prompt-') as folder,
              cli_session({'codex_source': source}, None) as (session, env)):
            work = Path(folder)
            result = work / 'reply.txt'
            args = base_command(dict(session, gpt_model=config.model, gpt_reasoning_effort=config.reasoning_effort))
            if not args[0]:
                raise AgentError('找不到 Codex CLI，请设置 JEV_CODEX_BIN。')
            args.extend(['--output-last-message', str(result)])
            if schema is not None:
                path = work / 'schema.json'
                path.write_text(json.dumps(schema, ensure_ascii=False), encoding='utf-8')
                args.extend(['--output-schema', str(path)])
            for i, image in enumerate(images):
                path = work / f'image-{i}.jpg'
                path.write_bytes(image)
                args.extend(['--image', str(path)])
            prompt = 'Answer the following request directly. Do not use tools or access files.\n'
            if schema is not None or json_mode:
                prompt += 'Return only JSON, without Markdown fences.\n'
            prompt += system + '\n\nInput:\n' + user
            process = await asyncio.create_subprocess_exec(
                *args, '--', '-', cwd=work, env=env, start_new_session=True,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
            try:
                events, _ = await process.communicate(prompt.encode())
            finally:
                if process.returncode is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    await process.wait()
            if process.returncode or not result.is_file():
                raise AgentError('ChatGPT 请求失败，请检查所选账号的登录、模型权限和额度。')
            text = result.read_text(encoding='utf-8')
            if not text.strip() or len(text) > 100_000:
                raise AgentError('Codex CLI 返回的回答为空或超出长度限制。')
            usage = {}
            for line in events.splitlines():
                event = json.loads(line)
                if isinstance(event, dict) and event.get('type') == 'turn.completed':
                    raw = event.get('usage')
                    if isinstance(raw, dict):
                        if 'cached_input_tokens' in raw:
                            raw['cached_tokens'] = raw['cached_input_tokens']
                        usage = token_usage(raw)
            return {'text': text, 'model': config.model, 'usage': usage}
    except (OSError, ValueError, TypeError):
        raise AgentError('无法通过所选 ChatGPT 账号完成请求，请检查 Codex CLI 和账号配置。') from None
