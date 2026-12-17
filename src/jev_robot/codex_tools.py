"""Run-scoped Codex tools for a single simulated robot."""
import asyncio
import io
from secrets import token_hex
from threading import Thread
from typing import Annotated, Literal

import numpy as np
from mcp.server.fastmcp import FastMCP, Image as ToolImage
from PIL import Image
from pydantic import Field, StrictInt

from jev_robot.vlm_direct import Action
from skillfactory.tools.sam31 import Sam31Client


def picture(pixels):
    stream = io.BytesIO()
    Image.fromarray(pixels).save(stream, format="JPEG", quality=92)
    return ToolImage(data=stream.getvalue(), format="jpeg")


async def segment_frame(rgb, prompt):
    from concurrent.futures import Future

    result = Future()

    def compute():
        if result.set_running_or_notify_cancel():
            try:
                result.set_result(Sam31Client().segment(rgb, prompt))
            except Exception as exc:
                result.set_exception(exc)

    Thread(target=compute, daemon=True, name='codex-sam31').start()
    return await asyncio.wrap_future(result)


def robot_server(robot, before, after, tick_allowed, failed):
    lock = asyncio.Lock()

    class RobotServer(FastMCP):
        async def call_tool(self, name, arguments):
            async with lock:
                before(name, arguments)
                try:
                    return await super().call_tool(name, arguments)
                except Exception as exc:
                    failed(name, str(exc))
                    raise

    server = RobotServer("JevRobot", stateless_http=True, json_response=True)
    frames = {}
    sequence = 0

    def frame_for(frame_id):
        if frame_id not in frames:
            raise ValueError("Unknown or expired frame; observe again (last four captures retained)")
        return frames[frame_id]

    @server.tool(structured_output=False)
    def observe(camera: Literal['fixed', 'wrist'] = 'fixed'):
        """Capture RGB and robot state. Returns frame_id for aligned depth and segmentation."""
        nonlocal sequence
        frame = robot.robot.read_camera(None if camera == 'fixed' else 'wrist')
        sequence += 1
        frame_id = f'frame-{sequence}'
        if len(frames) == 4:
            del frames[next(iter(frames))]
        frames[frame_id] = frame, {}
        state = dict(frame_id=frame_id, camera=camera, calibration=frame.get('calibration'),
                     has_depth='depth_m' in frame, robot=robot.state(), step=robot.steps())
        after('observe', state)
        return [state, picture(frame['rgb'])]

    @server.tool(structured_output=False)
    async def segment(frame_id: str, prompt: Annotated[str, Field(min_length=1, max_length=512)]):
        """Run SAM3.1 text segmentation on a captured RGB; return mask IDs, boxes and overlay."""
        frame, masks = frame_for(frame_id)
        response = await segment_frame(frame['rgb'], prompt)
        instances = response['instances']
        overlay = frame['rgb'].copy()
        masks.clear()
        objects = []
        batch = token_hex(4)
        for index, item in enumerate(instances[:16]):
            mask_id = f'{frame_id}:{batch}:{index}'
            mask = item['mask']
            masks[mask_id] = mask
            tint = np.array([(67 * index + 80) % 256, 220, (117 * index + 20) % 256])
            overlay[mask] = (overlay[mask] + tint) / 2
            objects.append({'mask_id': mask_id, 'score': item['score'], 'box_xyxy': item['box_xyxy']})
        result = {'frame_id': frame_id, 'objects': objects}
        after('segment', result)
        return [result, picture(overlay)]

    @server.tool()
    def read_depth(frame_id: str, pixel: tuple[StrictInt, StrictInt] | None = None, mask_id: str | None = None):
        """Read optical depth in meters for exactly one [x,y] pixel or same-frame SAM mask (median)."""
        frame, masks = frame_for(frame_id)
        depth = frame.get('depth_m')
        if depth is None:
            raise ValueError('No aligned metric depth for this capture')
        if (pixel is None) == (mask_id is None):
            raise ValueError('Specify exactly one pixel or mask_id')
        if pixel is not None:
            column, row = pixel
            if not (0 <= row < depth.shape[0] and 0 <= column < depth.shape[1]):
                raise ValueError('Pixel outside frame')
            values = np.array([depth[row, column]])
        else:
            if mask_id not in masks:
                raise ValueError('Mask is not from the most recent segment call on this frame')
            values = depth[masks[mask_id]]
        valid = values[np.isfinite(values) & (values > 0)]
        result = {'frame_id': frame_id, 'depth_m': float(np.median(valid)) if valid.size else None,
                  'valid_pixels': int(valid.size)}
        after('read_depth', result)
        return result

    @server.tool()
    def act(action: Action):
        """Apply normalized world-frame XYZ translation (0.05m/unit), axis-angle rotation (0.5rad/unit), and gripper at 20Hz."""
        start = robot.steps()
        for _ in range(action.repeat):
            if not tick_allowed():
                break
            robot.step(action)
        result = {'action': action.model_dump(), 'ticks': robot.steps() - start, 'robot': robot.state()}
        after('act', result)
        return result

    return server
