"""Run RoboDojo's native evaluation loop in its own Isaac Sim environment."""
from __future__ import annotations

import os
import time
import traceback
from importlib.metadata import version
from pathlib import Path


def launch_app(headless):
    import isaacsim
    from isaaclab.app import AppLauncher

    isaac6 = version('isaacsim') == '6.0.0.1'
    kit_args = ('--/crashreporter/enabled=false'
                ' --/app/updateOrder/checkForHydraRenderComplete=1000'
                ' --/app/renderer/waitIdle=true --/app/hydraEngine/waitIdle=true')
    options = {}
    if isaac6:
        kit_args += (' --/app/useFabricSceneDelegate=false --enable isaacsim.sensors.camera'
                     ' --enable isaacsim.replicator.behavior')
        options['experience'] = str(Path(isaacsim.__file__).parent / 'apps/isaacsim.exp.base.python.kit')
    else:
        kit_args += ' --/rtx/dataWindow/fitOutputToDataWindow=true'
    app = AppLauncher(headless=headless, enable_cameras=True, device='cuda:0', kit_args=kit_args,
                      **options).app
    if isaac6:
        import carb
        import omni.physx

        carb.settings.get_settings().set_bool('/isaaclab/cameras_enabled', True)
        # The pinned tasks import the old name for the same interface.
        omni.physx.acquire_physx_interface = omni.physx.get_physx_interface
    return app


class LocalEvaluationClient:
    """Evaluation reset uses the stock client hook. Jev drives actions in-process."""

    def __init__(self, **kwargs):
        pass

    def call(self, *, func_name):
        if func_name != 'reset':
            raise ValueError(f'Unexpected RoboDojo client call: {func_name}')


def single_environment_capture(manager, env_ids=None, cam_ids=None):
    """Read the same native render products without the multi-env tiling kernel."""
    import numpy as np

    from env.camera_manager.capture.camera_view import ANNOTATOR_SPEC

    if manager.num_envs != 1:
        raise ValueError('JevRobot RoboDojo capture expects one environment')
    env_ids = (0,) if env_ids is None else env_ids
    if any(env_id != 0 for env_id in env_ids):
        raise IndexError('Only RoboDojo environment 0 is active')
    cam_ids = range(len(manager.tiled_cameras)) if cam_ids is None else cam_ids
    result = []
    empty_outputs = []
    for idx in cam_ids:
        view = manager.tiled_cameras[idx]
        width, height = view.camera_resolution
        camera = {}
        for name in manager.annotator_type[idx]:
            spec = ANNOTATOR_SPEC[name]
            raw = view._annotators[spec['name']].get_data(device='cpu')
            image, info = (raw['data'], raw['info']) if isinstance(raw, dict) else (raw, {})
            if not getattr(image, 'size', 0):
                empty_outputs.append((view._render_product_path, spec['name']))
                continue
            image = image.numpy() if hasattr(image, 'numpy') else np.asarray(image)
            image = image.reshape(height, width, spec['channels'])
            camera[name] = [{'data': image, 'info': info} for _ in env_ids]
        result.append(camera)
    if empty_outputs:
        raise RuntimeError(f'RoboDojo RTX cameras returned no frame: {empty_outputs}')
    return result


def single_camera_view():
    import omni.replicator.core as rep

    from env.camera_manager.capture.camera_view import ANNOTATOR_SPEC, CameraView

    class SingleCameraView(CameraView):
        def _setup_tiled_sensor(self):
            self._render_product = rep.create.render_product(self.prim_paths[0], self.camera_resolution)
            self._render_product_path = self._render_product.path
            for name in self._output_annotators:
                key = ANNOTATOR_SPEC[name]['name']
                annotator = rep.AnnotatorRegistry.get_annotator('rgb' if key == 'rgba' else key, device='cpu')
                annotator.attach(self._render_product_path)
                self._annotators[key] = annotator

    return SingleCameraView


def create_world(config, app):
    from types import MethodType

    from omegaconf import OmegaConf

    import env.global_configs as paths

    assets = Path(config['robodojo_assets'])
    paths.ASSETS_PATH = str(assets)
    paths.ROBOTS_PATH = str(assets / 'Robots')
    paths.OBJECTS_PATH = str(assets / 'Object/RoboDojo')

    from src.eval_client import eval_env
    from env.camera_manager.capture import tiled_capture_manager
    from task.RoboDojo.task_registry import task_config_path
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    scene = config['task']['environment']['scene']
    root = Path(paths.ROOT_DIR)
    eval_cfg = load_yaml(root / 'env_cfg/arx_x5.yml')
    eval_cfg.update(task_name=scene, num_envs=1, device_id=0, eval_batch=False,
                    policy_name='jevrobot', seed=config['seed'])
    eval_cfg['observation']['vision'].update(depth=True, approximate_depth=False)
    native = OmegaConf.create({
        section: load_yaml(root / 'env_cfg' / section / f'{name}.yml')
        for section, name in eval_cfg['config'].items()
    })
    native.eval_cfg = eval_cfg
    native.deploy_cfg = {'port': 0}
    native.task_env = load_yaml(task_config_path(root / 'task/RoboDojo/config', scene))
    native.sim.scene.num_envs = 1
    native.sim.seed = [0]
    native, count = process_config(process_randomization(native), scene)
    native.eval_cfg.eval_num = count
    native.camera.default_frequency = eval_cfg['observation']['collect_freq']
    for name in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
        native.camera.annotator[name].distance_to_image_plane_capture = {
            'type': 'distance_to_image_plane', 'device': 'cpu'}

    eval_env.WsModelClient = LocalEvaluationClient
    tiled_capture_manager.CameraView = single_camera_view()
    world = eval_env.create_eval_env(native, app)
    world.capture_manager.step = MethodType(single_environment_capture, world.capture_manager)
    # The workbench owns recordings and their storage paths.
    world._stream_vision = lambda *_: None
    return world


def evaluate(world, *, final=False):
    rewards = world.reward_manager
    if world.end_flag[0]:
        success = bool(world.success[0])
    else:
        success = bool(rewards.get_reward(final_check=final, env_idx_list=[0])[0] > 1 - 1e-3)
    result = {'task_success': success, 'source': 'robodojo/native_reward',
              'state_assisted': True, 'policy_access': False,
              'native_action_steps': world.take_action_cnt[0]}
    if final:
        if 0 in world.unstable_envs:
            raise RuntimeError('RoboDojo excluded this unstable episode from evaluation')
        result['score'] = 1.0 if success else float(rewards.get_score(reward_lst=[0.0])[0]) / 100.0
    return result


def run_worker(config, run_dir, events, stop, *, app):
    from cap_policy.robotics.capabilities import runtime_skills
    from cap_policy.robotics.perception import PerceptionError
    from cap_policy.runtime.media import StreamingRecording
    from cap_policy.runtime.runtime_support import _check_stop, _emit, _StopRequested, _write_json
    from cap_policy.runtime.simulation import _snapshot
    from jev_robot.robodojo_robot import RoboDojoRobot
    from jev_robot.waypoint_sensors import record_sensor_evaluation

    path = Path(run_dir).resolve()
    path.joinpath('keyframes').mkdir(parents=True, exist_ok=True)
    os.environ['JEV_ROBOT_RUN_DIR'] = str(path)
    started = time.monotonic()
    world = robot = None
    result = {'status': 'infra_failed', 'program_status': 'not_run', 'task_success': None}
    # cuRobo's native IK differentiates its pose cost, including during startup.
    try:
        try:
            _check_stop(stop)
            _emit(events, 'status', 'Loading RoboDojo evaluation layout', phase='initializing')
            world = create_world(config, app)
            layout = config['task']['environment']['init_state_id']
            world.reset(seed=[layout])
            if world.end_flag[0]:
                raise RuntimeError(f'RoboDojo marked layout {layout} as unstable')
            world.run_reward()
            if hasattr(world, 'get_score'):
                world.get_score()
            _check_stop(stop)
            instruction = world.obs_manager.instruction[0].strip()
            if not instruction:
                raise ValueError('RoboDojo did not supply an instruction for the selected layout')
            select_push_arm = config['task']['environment']['scene'] in {'push_T', 'push_T_random'}
            environment = {
                'environment': config['task']['environment'], 'instruction': instruction,
                'seed': config['seed'], 'layout_id': layout, 'native_step_limit': world.step_lim,
                'isaacsim_version': version('isaacsim'),
                'policy_observation_mode': 'sensor_only_rgbd_and_encoders',
                'controlled_arm': None if select_push_arm else 'right',
            }
            _write_json(path / 'environment.json', environment)
            _emit(events, 'task_instruction', instruction, phase='ready', data={'instruction': instruction})
            recording = StreamingRecording(path) if config['mode'] == 'run' else None
            robot = RoboDojoRobot(world, path, events, stop, video_writer=recording,
                                  wrist_enabled=config.get('observation_config', {}).get('wrist_rgb_enabled', False))
            environment.update(available_arms=list(robot.arms),
                               arm_policy='per_waypoint' if robot.waypoint_arms else 'fixed')
            _write_json(path / 'environment.json', environment)
            _snapshot(robot, 'initial')
            if config['mode'] == 'preview':
                result.update(status='preview_ready', reason='RoboDojo evaluation layout is ready')
            else:
                from cap_policy.coding.programs import ProgramArtifact
                from jev_robot.waypoint_sensors import SENSOR_PROGRAM_PREFIX

                program = ProgramArtifact.from_dict(config['program'])
                if program.origin != 'jev_robot' or not program.id.startswith(SENSOR_PROGRAM_PREFIX):
                    raise ValueError('RoboDojo requires the trusted Jev RGB-D waypoint program')
                _emit(events, 'status', 'Running RoboDojo evaluation', phase='running', data={'status': 'running'})
                result['program_status'] = 'running'
                facade = robot.waypoint_facade(lambda: evaluate(world)['task_success'], select_push_arm=select_push_arm)
                facade.native_instruction = instruction
                try:
                    report = program.execute(facade, runtime_skills(event_queue=events, evidence_dir=path))
                finally:
                    if robot.waypoint_arms or select_push_arm:
                        environment.update(controlled_arm=robot.arm_side, arm_selection=robot.arm_selection)
                        _write_json(path / 'environment.json', environment)
                _check_stop(stop)
                evaluation = evaluate(world, final=True)
                _write_json(path / 'evaluation/result.json', evaluation)
                record_sensor_evaluation(path, evaluation)
                _emit(events, 'verification', 'RoboDojo evaluation complete', phase='verification',
                      data={**evaluation, 'evaluation_ref': 'evaluation/result.json'})
                complete = report.get('status') == 'completed'
                result.update(status='succeeded' if evaluation['task_success'] and complete else 'failed',
                              task_success=evaluation['task_success'],
                              program_status='completed' if complete else 'stopped',
                              reason=report.get('reason') or 'RoboDojo evaluation completed')
            _snapshot(robot, 'final')
        except _StopRequested as exc:
            result.update(status='cancelled', program_status='cancelled', reason=str(exc))
        except PerceptionError as exc:
            result.update(status='failed', program_status='error', reason=str(exc))
        except Exception as exc:
            traceback.print_exc()
            result.update(status='infra_failed', reason=str(exc))
            if result['program_status'] == 'running':
                result['program_status'] = 'error'
        finally:
            if robot is not None and robot.video_writer is not None:
                robot.video_writer.close()
            if world is not None:
                world.close()
    finally:
        result['metrics'] = {'elapsed_seconds': time.monotonic() - started,
                         'control_steps': robot.control_steps if robot else 0,
                         'frame_count': robot.frame_index + 1 if robot else 0}
    _emit(events, 'finished', result['reason'], phase='finished', data=result)


if __name__ == '__main__':
    from skillfactory.worker import main

    main(launch_app=launch_app, run_worker=run_worker, isaacsim_version=('5.1.0.0', '6.0.0.1'),
         pass_app=True)
