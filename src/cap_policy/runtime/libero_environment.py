"""Official LIBERO tasks on our versioned modern runtime profile.

Setup may restore official states. Only the SensorDriver crosses the policy
boundary; BDDL truth predicates are queried by evaluate(), after code returns.
"""
from __future__ import annotations

import hashlib
import json
import os
from importlib.metadata import version

import numpy as np

from cap_policy import PACKAGE_ROOT, PROJECT_ROOT
from cap_policy.robotics.kinematics import PandaKinematics
from cap_policy.robotics.perception import CameraCalibration
from cap_policy.runtime.environments import SensorDriver
from cap_policy.runtime.libero_benchmark import (
    RESOURCE_ROOT,
    REVISION,
    SUITE_STEP_LIMITS,
    evaluation_step_limit,
    load_initial_states,
    prepare_import,
    tasks,
)
from cap_policy.runtime.media import DISPLAY_FRAME_SIZE
from cap_policy.runtime.runtime_support import CONTROL_HZ

CALIBRATION_PATH = PACKAGE_ROOT / 'assets' / 'libero_calibration.json'


class LiberoEnvironment:
    id = 'libero'
    camera_name = 'agentview'
    settle_steps = 10

    def __init__(self, specification: dict):
        key = (specification.get('suite'), specification.get('task_name'))
        self.task = next((t for t in tasks(include_pro=True) if (t['suite'], t['task_name']) == key), None)
        if self.task is None:
            raise ValueError('未注册的 LIBERO 任务')
        self.specification = dict(specification)
        self.resource_root, self.revision = RESOURCE_ROOT, REVISION
        self.profile, self.calibration_path = 'libero-modern-1', CALIBRATION_PATH
        if self.task.get('benchmark') == 'libero_pro':
            from cap_policy.runtime import libero_pro
            self.resource_root, self.revision = libero_pro.RESOURCE_ROOT, libero_pro.REVISION
            self.profile, self.calibration_path = libero_pro.PROFILE, libero_pro.CALIBRATION_PATH
        self.init_state_id = specification.get('init_state_id', 0)
        if type(self.init_state_id) is not int or not 0 <= self.init_state_id < self.task['init_state_count']:
            raise ValueError('LIBERO 初始状态编号越界')
        self._states = None
        self.reset_metadata = {}

    def make_env(self, seed: int, max_steps: int, backend: str):
        if backend not in {'egl', 'osmesa', 'glfw'}:
            raise ValueError('无效渲染后端')
        os.environ['MUJOCO_GL'] = backend
        if backend in {'egl', 'osmesa'}:
            os.environ['PYOPENGL_PLATFORM'] = backend
        prepare_import(self.task['suite'])
        from libero.libero.envs import TASK_MAPPING
        from libero.libero.envs.bddl_utils import get_problem_info
        from robosuite.controllers.composite.composite_controller_factory import (
            load_composite_controller_config,
        )
        resource_suite = self.task.get('resource_suite', self.task['suite'])
        bddl = self.resource_root/'bddl_files'/resource_suite/(self.task['task_name']+'.bddl')
        initial = self.resource_root/'init_files'/resource_suite/(self.task['task_name']+'.pruned_init')
        for path, key in ((bddl, 'bddl_sha256'), (initial, 'init_sha256')):
            if hashlib.sha256(path.read_bytes()).hexdigest() != self.task['resource_hashes'][key]:
                raise RuntimeError(f'LIBERO resource changed: {path.name}; reinstall/validate')
        self._states = load_initial_states(initial)
        self.seed = seed
        np.random.seed(seed)  # Official legacy placement samplers use NumPy global RNG.
        controller = load_composite_controller_config(robot='Panda')
        controller['body_parts']['right']['input_ref_frame'] = 'world'
        options = {'robots': ['Panda'], 'controller_configs': controller,
                       'initialization_noise': None, 'use_object_obs': False, 'use_camera_obs': False,
                       'has_renderer': False, 'has_offscreen_renderer': True, 'hard_reset': False,
                       'lite_physics': False, 'control_freq': CONTROL_HZ,
                       'camera_names': ['agentview'], 'seed': seed, 'reward_shaping': False}
        # Upstream wrapper targets 1.4 controller APIs and retries reset without a
        # bound; instantiate its registered task class directly instead.
        problem = get_problem_info(str(bddl))['problem_name']
        metadata = json.loads(json.dumps(options))
        env = TASK_MAPPING[problem](str(bddl), **options)
        metadata.update(horizon=env.horizon, ignore_done=env.ignore_done,
                        evaluation_max_steps=evaluation_step_limit(self.task['suite']),
                        evaluation_step_limit_source=('project_suite_override'
                            if self.task.get('base_suite', self.task['suite']) in SUITE_STEP_LIMITS else 'upstream_eval_config'),
                        evaluation_config='libero/configs/eval/default.yaml')
        metadata.update(profile=self.profile, revision=self.revision,
                        bddl_version=version('bddl'),
                        patch_sha256=hashlib.sha256((PROJECT_ROOT/'benchmarks/patches/libero-robosuite-1.5.patch').read_bytes()).hexdigest(),
                        suite=self.task['suite'], task_name=self.task['task_name'],
                        init_state_id=self.init_state_id, bddl_sha256=self.task['resource_hashes']['bddl_sha256'])
        if self.task.get('benchmark') == 'libero_pro':
            metadata.update(benchmark='libero_pro', data_revision=self.task['data_revision'],
                            base_suite=self.task['base_suite'], perturbation=self.task['perturbation'])
        return env, metadata

    def reset(self, env):
        np.random.seed(self.seed)
        env.rng = np.random.default_rng(self.seed)
        env.reset()
        state = self._states[self.init_state_id].copy()
        expected = env.sim.get_state().flatten().shape
        if state.shape != expected:
            raise RuntimeError(f'Official initial-state shape {state.shape} != runtime {expected}')
        env.sim.set_state_from_flattened(state)
        env.sim.forward()
        env._post_process()
        env._update_observables(force=True)
        self.reset_metadata = {
            'layout_sampling': 'official pruned_init state restored explicitly',
            'reset_sequence': 'reset, set initial state, forward, then 10 control steps',
            'init_state_id': self.init_state_id,
            'initial_state_sha256': hashlib.sha256(state.tobytes()).hexdigest(),
            'seed_role': 'RNG only; init_state_id determines the restored layout',
        }

    def primitive_options(self):
        if not self.calibration_path.exists():
            flag = ' --libero-pro' if self.task.get('benchmark') == 'libero_pro' else ''
            raise RuntimeError('LIBERO calibration missing: run python scripts/validate_libero.py --calibrate' + flag)
        document = json.loads(self.calibration_path.read_text())
        if document.get('profile') != self.profile:
            raise RuntimeError('LIBERO 标定 profile 不匹配')
        for package in ('robosuite', 'mujoco'):
            if document['versions'][package] != version(package):
                raise RuntimeError(f'{package} 版本与已验证标定不同，请先重新验证环境')
        profile = document['tasks'][self.task['id']]
        geometry = json.loads((CALIBRATION_PATH.parent/'panda_kinematics.json').read_text())
        geometry.update(profile['robot_mount'])
        from cap_policy.robotics.wrist_camera import WristCameraModel
        calibration = CameraCalibration(**profile['camera'])
        return {'kinematics': PandaKinematics(geometry),
                    'camera_calibration': calibration,
                    'wrist_camera_model': WristCameraModel(near_m=calibration.near_m, far_m=calibration.far_m),
                    'workspace_low': profile['workspace_low'], 'workspace_high': profile['workspace_high']}

    def camera_capabilities(self, env):
        from cap_policy.robotics.observation import WRIST_SENSOR, WRIST_SIZE
        try:
            supported = env.sim.model.camera_name2id(WRIST_SENSOR) >= 0
        except (ValueError, KeyError):
            supported = False
        return {'wrist_rgb': {'supported': supported, 'sensor_name': WRIST_SENSOR,
                              'width': WRIST_SIZE, 'height': WRIST_SIZE},
                'wrist_rgbd': {'supported': supported, 'sensor_name': WRIST_SENSOR,
                               'width': WRIST_SIZE, 'height': WRIST_SIZE,
                               'calibration_source': 'encoder_fk_and_fixed_eye_in_hand_mount'}}

    def create_sensors(self, env):
        return SensorDriver(env)

    def step_action(self, env, action):
        env.step(action)  # Discard simulator reward, truth observations and info.

    def render_frame(self, env, *, wide=False):
        # A wider viewport extends the horizontal field of view of the fixed camera.
        width = DISPLAY_FRAME_SIZE * 3 // 2 if wide else DISPLAY_FRAME_SIZE
        return env.sim.render(width=width, height=DISPLAY_FRAME_SIZE,
                              camera_name=self.camera_name)

    def evaluate(self, env):
        return {'task_success': bool(env._check_success()), 'source': 'libero/bddl_goal',
                'profile': self.profile, 'policy_access': False, 'state_assisted': True,
                'note': '官方目标谓词；现代依赖移植环境，不声称与原论文物理轨迹逐位一致。'}
