import asyncio
import json
import os
import sys
import threading

import numpy as np
import pytest

pytest.importorskip('mcp.server.fastmcp')
from mcp.server.fastmcp.exceptions import ToolError

from jev_robot import codex_control
from cap_policy.runtime.runtime_support import _StopRequested
from jev_robot.app import StartRequest, program_for
from jev_robot.codex_tools import robot_server
from test_vlm_direct import action, direct


def test_frame_depth_mask_identity_and_actions(direct, monkeypatch):
    native, robot = direct
    mask = np.eye(8, dtype=bool)
    monkeypatch.setattr('jev_robot.codex_tools.Sam31Client.segment', lambda *args: {
        'instances': [{'mask': mask, 'score': .9, 'box_xyxy': [0, 0, 8, 8]}]})
    server = robot_server(robot, lambda *_: None, lambda *_: None, lambda: True, lambda *_: None)

    async def run():
        assert {tool.name for tool in await server.list_tools()} == {'observe', 'segment', 'read_depth', 'act'}
        data, image = await server.call_tool('observe', {})
        assert image.type == 'image' and image.mimeType == 'image/jpeg'
        state = json.loads(data.text)
        assert 'object_pose' not in state['robot']
        frame = state['frame_id']
        result, overlay = await server.call_tool('segment', {'frame_id': frame, 'prompt': 'red cup'})
        mask_id = json.loads(result.text)['objects'][0]['mask_id']
        assert overlay.type == 'image'
        result, = await server.call_tool('read_depth', {'frame_id': frame, 'mask_id': mask_id})
        assert json.loads(result.text)['valid_pixels'] == 8
        wrist, _ = await server.call_tool('observe', {'camera': 'wrist'})
        with pytest.raises(ToolError, match='Mask|mask'):
            await server.call_tool('read_depth', {'frame_id': json.loads(wrist.text)['frame_id'], 'mask_id': mask_id})
        with pytest.raises(ToolError):
            await server.call_tool('act', {'action': action([4, 0, 0])})
        await server.call_tool('act', {'action': action(repeat=2)})
        assert len(native.actions) == 2

    asyncio.run(run())


CLIENT = '''
import asyncio, httpx, json, os, sys, time
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

async def main():
    url = sys.argv[1]
    async with httpx.AsyncClient() as client:
        assert (await client.post(url, json={})).status_code == 403
        client.headers['Authorization'] = 'Bearer ' + os.environ['JEV_ROBOT_MCP_TOKEN']
        async with streamable_http_client(url, http_client=client) as (rd, wr, _):
            async with ClientSession(rd, wr) as session:
                await session.initialize()
                obs = await session.call_tool('observe', {'camera':'fixed'})
                assert obs.content[1].type == 'image'
                frame_id = json.loads(obs.content[0].text)['frame_id']
                depth = await session.call_tool('read_depth', {'frame_id':frame_id, 'pixel':[2,3]})
                assert json.loads(depth.content[0].text)['depth_m'] == 1
                result = await session.call_tool('act', {'action': {'translation':[0,0,.1], 'rotation':[0,0,0],
                    'gripper':'close','repeat':2}})
                assert not result.isError
asyncio.run(main())
print(json.dumps({'type':'turn.completed','usage':{'input_tokens':23,'output_tokens':4}}), flush=True)
'''


@pytest.mark.parametrize('budget,seconds,reason,ticks', [(5, 1, 'model_finished', 2), (2, 1, 'tool_budget', 0),
                                                        (5, .05, 'physics_budget', 1)])
def test_cli_session_over_authenticated_http(direct, monkeypatch, budget, seconds, reason, ticks):
    native, robot = direct
    monkeypatch.setattr(codex_control, 'command', lambda url, _: [sys.executable, '-c', CLIENT, url])
    report = codex_control.execute(robot, {'instruction': 'test', 'max_tool_calls': budget,
                                           'max_physics_seconds': seconds, 'timeout': 10})
    assert report.get('reason') == reason, report
    assert len(native.actions) == ticks
    if reason == 'model_finished':
        assert report['gpt']['input_tokens'] == 23
    assert report['tool_calls'] <= budget
    assert 'JEV_ROBOT_MCP_TOKEN' not in os.environ


def test_codex_program_routing_and_consent_budgets():
    options = StartRequest(task_id='libero_spatial/0', control_mode='codex-tools').model_dump()
    assert options['max_tool_calls'] == 50 and options['max_gpt_calls'] is None
    program = program_for(options)
    assert program.id.startswith(codex_control.PROGRAM_PREFIX) and 'from jev_robot.codex_control' in program.source
    for invalid in ({'use_simulator_truth': True}, {'max_gpt_calls': 2}, {'max_tool_calls': 0}):
        with pytest.raises(ValueError):
            StartRequest(task_id='test', control_mode='codex-tools', **invalid)


def test_cancellation_stops_idle_cli(direct, monkeypatch, tmp_path):
    native, robot = direct
    monkeypatch.setattr(codex_control, 'command', lambda *_: [sys.executable, '-c', 'import time; time.sleep(60)'])
    threading.Timer(.3, native.stop_event.set).start()
    with pytest.raises(_StopRequested):
        codex_control.execute(robot, {'instruction': 'test', 'max_tool_calls': 10, 'max_physics_seconds': 1})
    assert json.loads((tmp_path / 'jev/report.json').read_text())['status'] == 'cancelled'
    assert not native.actions
