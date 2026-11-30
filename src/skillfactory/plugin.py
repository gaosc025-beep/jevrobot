"""Explicit Isaac backend; no simulator imports in the workbench process."""
from __future__ import annotations

import os
from pathlib import Path

from cap_policy.coding.programs import ProgramArtifact
from cap_policy.robotics.capabilities import interface_context as panda_interface
from cap_policy.runtime.plugins import ExperimentPlugin
from skillfactory.config import GraspScene
from skillfactory.runtime_profile import DEFAULT_PYTHON, runtime_versions


def resolve_python(value=None):
    runtime_versions()
    candidate = Path(value or os.environ.get('ISAAC_SIM_PYTHON', '') or
                     DEFAULT_PYTHON).expanduser().absolute()
    if not candidate.is_file() or not os.access(candidate, os.X_OK):
        raise ValueError('Isaac 6 Python not found. Prepare .venv-isaac6 or set ISAAC_SIM_PYTHON; '
                         'see config/isaac/ROBOLAB.md.')
    return candidate


def interface_context(*, wrist_rgb=False, wrist_rgbd=False):
    from skillfactory.tools.integration import extend_interface

    context = panda_interface(wrist_rgb=wrist_rgb, wrist_rgbd=wrist_rgbd)
    # The robosuite tool geometry is not the USD Franka tool geometry.
    context['robot_description']['geometry'] = [
        {'name': 'controlled_reference', 'description':
         'Isaac Franka Lula right_gripper frame, at the nominal grasp center; '
         'move_to positions are world-frame meters; rotate_to sets absolute world-frame xyzw orientation.'},
        {'name': 'gripper', 'description':
         'Parallel jaws with up to 0.08 m opening. Use RGB-D to locate the object, '
         'approach from above with fingers pointing down, close, lift and hold. '
         'Do not assume a robosuite tool offset or access simulator object state.'},
    ]
    return extend_interface(context)


def robot_description(**kwargs):
    return interface_context(**kwargs)['robot_description']


def preview_program(task):
    return ProgramArtifact(id='isaac_preview', source='def run(robot):\n    pass\n',
                           origin='preview_only')


def make_plugin(python=None, *, headless=True, scene=None, pick_place_scene=None):
    from functools import partial

    from skillfactory.bridge import isaac_worker
    settings = GraspScene.from_dict(scene).to_dict()
    settings['franka_usd'] = settings['franka_usd'] or os.environ.get('ISAAC_FRANKA_USD')
    task = {'id': 'isaac_franka_lift', 'title': 'Isaac Sim · Franka 抓取',
            'description': 'Milestone 2：Franka Panda 抓取桌面红色方块并稳定抬升。',
            'language': 'Grasp the red cube on the table, lift it at least 10 cm and hold it steadily.',
            'default_seed': 7, 'robot': 'Franka Panda', 'requires_program': True,
            'success_description': '方块相对初始桌面位置抬升至少 10 cm，并低速保持至少 1 秒。',
            'environment': {'adapter': 'isaac_franka', 'scene': settings}}
    from skillfactory.pick_place import PickPlaceScene
    place_settings = PickPlaceScene.from_dict(pick_place_scene).to_dict()
    place_settings['franka_usd'] = place_settings['franka_usd'] or os.environ.get('ISAAC_FRANKA_USD')
    place_task = {'id': 'isaac_franka_pick_place', 'title': 'Isaac Sim · 方块放入收纳盒',
                  'description': '抓取红色方块，放入蓝色收纳盒，松开夹爪并撤离。',
                  'language': 'Pick up the red cube, place it inside the blue bin, release it, '
                              'and retract the gripper. The cube must remain stable inside the bin.',
                  'default_seed': 7, 'robot': 'Franka Panda', 'requires_program': True,
                  'success_description': '物体先被抬起，再置于盒内稳定至少 1 秒；夹爪松开且撤离。',
                  'environment': {'adapter': 'isaac_franka_pick_place', 'scene': place_settings}}
    return ExperimentPlugin(id='isaac_franka', version='2', tasks=[task, place_task],
                            primitives=interface_context(wrist_rgb=True, wrist_rgbd=True)['primitives'],
                            source=preview_program(task).source,
                            worker=partial(isaac_worker, python=str(resolve_python(python)),
                                           headless=headless),
                            observation_mode='rgbd', record_video=True,
                            program_factory=preview_program)
