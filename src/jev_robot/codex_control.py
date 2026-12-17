"""Bind a short-lived Codex CLI session to one live simulation via MCP."""
import asyncio
import json
import os
import secrets
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import uvicorn

from cap_policy.agents import codex_profiles
from cap_policy.agents.codex_cli import base_command, binary, cli_session
from cap_policy.runtime.runtime_support import CONTROL_HZ, _StopRequested, _write_json
from jev_robot.vlm_direct import PROGRAM_PREFIX as DIRECT_PREFIX
from jev_robot.waypoint_schema import DEFAULT_WALL_SECONDS

CONTROL_MODE = 'codex-tools'
PROGRAM_PREFIX = DIRECT_PREFIX + 'codex_'


class SourceCheckError(ValueError):
    def __init__(self, source, code):
        self.source = source
        self.key_rejected = code == 21
        self.login = code == 20 and source.split(':')[1] == 'chatgpt'
        messages = {
            20: 'ChatGPT 登录已失效，请重新授权同一账号。',
            21: '密钥已失效或被拒绝，请更新该来源的 API Key 或 Bridge 密钥组。',
            22: '账号未启用或计费异常，请检查订阅和账单。',
            23: '额度不足或请求受限，请检查额度或稍后重试。',
            24: '没有所选模型或工作区的访问权限。',
            25: '来源连接失败或验证超时，请检查网络后重试。',
            26: '未能确认来源可用，请检查模型、地址和服务配置。',
        }
        super().__init__(messages.get(code, '验证未完成，请检查来源配置或在来源管理器中重新登录同一账号。'))


def verify_source(source, *, renew=False):
    if source not in codex_profiles.choices(cli=True):
        raise ValueError('来源已移除，请刷新后重新选择。')
    if renew and source.split(':')[1] != 'chatgpt':
        raise ValueError('只有 ChatGPT 账号支持浏览器授权。')
    switcher = Path.home() / '.local/bin/codex-switch'
    if not switcher.is_file():
        switcher = Path.home() / 'codex/codex-switch'
    if not switcher.is_file():
        raise ValueError('未安装 codex-switch，无法验证所选来源。')
    command = [str(switcher), 'renew-chatgpt' if renew else 'verify', source]
    try:
        result = subprocess.run(command, env=dict(os.environ, JEV_CODEX_PROFILES=str(codex_profiles.directory().resolve())),
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                timeout=360 if renew else 48)
    except subprocess.TimeoutExpired:
        raise SourceCheckError(source, 25) from None
    except OSError:
        raise ValueError('无法启动 codex-switch，请检查安装和执行权限。') from None
    if result.returncode:
        raise SourceCheckError(source, result.returncode)


def source_options():
    options = []
    for key, label in codex_profiles.choices(cli=True).items():
        try:
            model = codex_profiles.read_profile(key, cli=True).model
        except ValueError:
            model = None
        options.append(dict(id=key, label=label, model=model, configured=bool(model)))
    return options


def current_source_status():
    try:
        return {'id': codex_profiles.current_source(), 'error': None}
    except ValueError as exc:
        return {'id': None, 'error': str(exc)}


def require_codex():
    if not binary():
        raise ValueError('找不到 Codex CLI：请把 codex 加入 PATH 或设置 JEV_CODEX_BIN。')
    try:
        import mcp.server.fastmcp  # noqa: F401
    except ImportError as exc:
        raise ValueError('请在运行环境安装 jevrobot[codex]。') from exc


def command(url, options):
    args = base_command(options)
    args += ['-c', f'mcp_servers.robot.url={json.dumps(url)}', '-c', 'mcp_servers.robot.required=true',
            '-c', 'mcp_servers.robot.default_tools_approval_mode="approve"',
            '-c', 'mcp_servers.robot.bearer_token_env_var="JEV_ROBOT_MCP_TOKEN"',
            '-c', 'mcp_servers.robot.tool_timeout_sec=360']
    return args + ['--', 'Control only the simulated robot through the robot MCP tools. Begin by observing. '
                   'Use short motions near contact; observe and correct after moving. Choose cameras, segmentation '
                   'and metric depth as needed. Do not use files, shell, or external tools. End your turn when '
                   'finished or unable to proceed. Robot task: ' + options['instruction']]


def execute(robot, options):
    return asyncio.run(_execute(robot, options))


async def _execute(robot, options):
    from jev_robot.codex_tools import robot_server

    directory = Path(os.environ['JEV_ROBOT_RUN_DIR']) / 'jev'
    directory.mkdir(parents=True, exist_ok=True)
    start, initial = time.monotonic(), robot.steps()
    limit = int(options['max_physics_seconds'] * CONTROL_HZ)
    remaining = robot.remaining_steps()
    if remaining is not None:
        limit = min(remaining, limit)
    deadline = start + options.get('timeout', DEFAULT_WALL_SECONDS)
    in_flight = False
    report = dict(control_mode=CONTROL_MODE, instruction=options['instruction'], status='running',
                  tool_calls=0, max_tool_calls=options['max_tool_calls'], executed_actions=0,
                  gpt={'model': options.get('gpt_model') or 'Codex default', 'usage_complete': False})

    def save():
        report.update(control_steps=robot.steps() - initial, elapsed_seconds=time.monotonic() - start,
                      physics_seconds=(robot.steps() - initial) / CONTROL_HZ)
        _write_json(directory / 'report.json', report)

    def trace(kind, message, data):
        with (directory / 'trace.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(type=kind, message=message, data=data), ensure_ascii=False) + '\n')

    def stopped():
        robot.check_stop()
        if (directory / 'cancel').exists():
            raise _StopRequested('用户请求停止')
        if robot.episode_ended():
            return 'benchmark_terminated'
        if time.monotonic() >= deadline:
            return 'wall_budget'
        if robot.steps() - initial >= limit:
            return 'physics_budget'
        return None

    def before(name, args):
        nonlocal in_flight
        reason = stopped()
        if reason or report['tool_calls'] >= report['max_tool_calls']:
            raise ValueError(reason or 'tool_budget')
        report['tool_calls'] += 1
        in_flight = True
        trace('vlm_tool_call', name, {'round': report['tool_calls'], 'arguments': args})
        save()

    def after(name, data):
        nonlocal in_flight
        in_flight = False
        trace('vlm_action' if name == 'act' else 'vlm_tool_result', name,
              {'round': report['tool_calls'], **data})
        if name == 'act' and data['ticks']:
            report['executed_actions'] += 1
        save()

    token = secrets.token_urlsafe(32)
    def failed(name, message):
        nonlocal in_flight
        in_flight = False
        trace('vlm_tool_error', name, {'round': report['tool_calls'], 'error': message[:1000]})

    app = robot_server(robot, before, after, lambda: not stopped(), failed).streamable_http_app()

    async def authenticated(scope, receive, send):
        if scope['type'] == 'http' and not secrets.compare_digest(
                dict(scope['headers']).get(b'authorization', b''), f'Bearer {token}'.encode()):
            await send({'type': 'http.response.start', 'status': 403, 'headers': []})
            await send({'type': 'http.response.body', 'body': b''})
        else:
            await app(scope, receive, send)

    server = uvicorn.Server(uvicorn.Config(authenticated, log_level='error', access_log=False,
                                            timeout_graceful_shutdown=1))
    process = server_task = reader = None
    save()
    with (socket.socket() as sock, tempfile.TemporaryDirectory(prefix='jev-codex-') as workspace,
          cli_session(options, token) as (session, env)):
        if session.get('codex_source'):
            report['gpt'].update(model=session['gpt_model'], api_source=session['codex_source'])
            save()
        try:
            sock.bind(('127.0.0.1', 0))
            server_task = asyncio.create_task(server.serve(sockets=[sock]))
            while not server.started:
                if server_task.done():
                    await server_task
                    raise RuntimeError('Robot MCP server failed to start')
                await asyncio.sleep(.02)
            url = f'http://127.0.0.1:{sock.getsockname()[1]}/mcp'
            process = await asyncio.create_subprocess_exec(*command(url, session), cwd=workspace,
                env=env, start_new_session=True,
                stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL, limit=16 * 1024 * 1024)

            async def read_events():
                async for line in process.stdout:
                    event = json.loads(line)
                    if event.get('type') == 'turn.completed':
                        usage = event.get('usage') or {}
                        report['gpt'].update({key: usage[key] for key in ('input_tokens', 'output_tokens',
                                              'cached_input_tokens') if key in usage})
                    elif event.get('type') in {'turn.failed', 'error'}:
                        report['cli_error'] = True

            reader = asyncio.create_task(read_events())
            while process.returncode is None or not reader.done():
                reason = stopped()
                if reason or (not in_flight and report['tool_calls'] >= report['max_tool_calls']):
                    break
                if reader.done():
                    reader.result()
                await asyncio.sleep(.05)
            reason = stopped() or ('tool_budget' if report['tool_calls'] >= report['max_tool_calls'] else None)
            if reason:
                report.update(status='completed' if reason == 'benchmark_terminated' else 'stopped', reason=reason)
            else:
                await reader
                if await process.wait() or report.get('cli_error'):
                    raise RuntimeError('Codex CLI 执行失败，请检查 CLI 版本、登录状态和模型权限。')
                report.update(status='completed', reason='model_finished')
        except _StopRequested:
            report.update(status='cancelled')
            raise
        except (OSError, ValueError, RuntimeError) as exc:
            report.update(status='failed', error=str(exc))
        finally:
            if process and process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await process.wait()
            if reader:
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
            server.should_exit = True
            if server_task:
                await server_task
            save()
    return report
