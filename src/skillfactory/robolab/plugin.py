"""RoboLab tasks on the existing Code as Policy workbench."""
from __future__ import annotations

from functools import partial

from cap_policy.runtime.plugins import ExperimentPlugin
from skillfactory.bridge import isaac_worker
from skillfactory.plugin import interface_context as isaac_interface
from skillfactory.plugin import preview_program
from skillfactory.robolab.catalog import resolve_python, tasks, validate_source


def interface_context(**kwargs):
    context = isaac_interface(**kwargs)
    for primitive in context['primitives']:
        if primitive['name'] == 'move_to':
            primitive['purpose'] = (
                'RoboLab-native Franka absolute IK: move the grasp center in world-frame meters, '
                'while preserving the commanded orientation; set orientation with rotate_to. '
                'The adapter already compensates the hand-to-TCP '
                'offset: a contact target is the observed object contact point, not that point '
                'plus a hand/finger length. Use a higher waypoint only for approach, then descend '
                'to the measured grasp section before closing. Completion requires both XYZ and orientation '
                'feedback within tolerance, including the preserved orientation. '
                'This uses RoboLab IK, not LIBERO robosuite OSC.')
        elif primitive['name'] == 'rotate_to':
            primitive['purpose'] += (
                ' RoboLab uses native Franka absolute IK, not LIBERO robosuite OSC. '
                'The held position is the grasp center, with the hand-to-TCP offset already handled.')
    # CodeAgent and Verifier consume capabilities, rather than the primitive registry.
    context['robot_description']['capabilities'] = [dict(item) for item in context['primitives']]
    context['robot_description']['geometry'] = [
        {'name': 'controlled_reference', 'description':
         'RoboLab Franka Panda. Both move_to(position) and get_robot_state().eef_position refer '
         'to the grasp center between the fingers, not the wrist or palm. '
         'The hand-to-grasp-center offset is handled internally. Never add it again to a '
         'depth-reconstructed object height; that leaves the fingers above the object. '
         'move_to uses world-frame meters; rotate_to uses absolute world-frame xyzw quaternions. '
         'Camera depth is optical-axis distance in meters. '
         'Only RGB-D and joint encoders are policy inputs.'},
        {'name': 'gripper', 'description':
         'Panda parallel fingers, maximum total opening 0.08 m. '
         'For an elongated object, compare the width across the closing direction with this '
         'opening, not its overall length. Color may identify a tool head while the exposed '
         'graspable shaft has a different color. '
         'RoboLab uses official task success conditions with the simulation time limit disabled.'},
        {'name': 'grasp_orientation', 'description':
         'The native differential IK is local and does not automatically choose a different '
         'inverse-kinematics branch at wrist joint limits. Before an open-jaw parallel grasp, '
         'the two orientations separated by 180 degrees around tool z have the same finger '
         'geometry. Compare both with the measured eef_quaternion_xyzw and prefer the nearer '
         'one; changing only the quaternion sign does not change physical orientation. '
         'A positional match with a large orientation error is not a completed move. '
         'Use measured joint/pose feedback to change approach when a requested pose stalls.'},
        {'name': 'episode_end', 'description':
         'RoboLab freezes physics after official task termination. Return after completing '
         'the requested manipulation; do not make a post-goal retreat or cleanup movement '
         'a requirement for program completion. A frozen end-effector cannot reach another '
         'move_to target after the episode has ended.'},
    ]
    return context


def robot_description(**kwargs):
    return interface_context(**kwargs)['robot_description']


def make_plugin(python=None, *, source=None, headless=True, instruction_type='default'):
    root = validate_source(source)
    entries = tasks(instruction_type=instruction_type)
    for task in entries:
        task['environment']['source_root'] = str(root)
    return ExperimentPlugin(
        id='robolab_franka', version='1', tasks=entries,
        primitives=interface_context(wrist_rgb=True, wrist_rgbd=True)['primitives'],
        source=preview_program(entries[0]).source,
        worker=partial(isaac_worker, python=str(resolve_python(python)), headless=headless,
                       worker_module='skillfactory.robolab.worker', python_paths=(str(root),)),
        observation_mode='rgbd', record_video=True, program_factory=preview_program,
    )
