"""Pinned upstream variations. Importing this module never loads the simulator."""
from __future__ import annotations

import ast
import hashlib
import re
from copy import deepcopy
from pathlib import Path

from skillfactory.robolab.catalog import REVISION, source_root, task_entry

KINDS = ('initial_pose', 'camera', 'lighting', 'background', 'table')


def literal_assignments(path: Path) -> dict:
    values = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = value
    return values


def available(task_id: str, root=None) -> dict:
    root = source_root(root)
    base = task_entry(task_id.removeprefix('robolab_'))
    initial = {}
    for path in sorted((root / 'robolab/tasks/randomize_initial_pose').glob('*.py')):
        for node in ast.parse(path.read_text()).body:
            if not isinstance(node, ast.ClassDef):
                continue
            names = {target.id: statement.value for statement in node.body
                     if isinstance(statement, ast.Assign) for target in statement.targets
                     if isinstance(target, ast.Name)}
            if 'task_name' in names and ast.literal_eval(names['task_name']) == base['task_class']:
                match = re.search(r'uniform_(\d+cm)$', path.stem)
                if match:
                    initial[match[1]] = {'task_file': str(path.relative_to(root)), 'task_class': node.name}
    if base['task_class'] == 'PinkSpoonInPotTask':
        initial['10cm'] = {
            'task_file': base['task_file'], 'task_class': base['task_class'],
            'provider': 'skillfactory_extension',
            'assets': ['pink_spaghetti_spoon', 'anza_medium'],
            'pose_range': {'x': [-.1, .1], 'y': [-.1, .1], 'z': [0., 0.]},
            'use_collision_check': True,
        }
    result = {'initial_pose': initial, 'camera': {name: {} for name in ('external', 'wrist', 'both')}}
    for kind, module in (('lighting', 'lighting'), ('background', 'backgrounds')):
        path = root / f'robolab/variations/{module}.py'
        result[kind] = {node.name: {} for node in ast.parse(path.read_text()).body
                        if isinstance(node, ast.ClassDef) and node.name.endswith('Cfg')}
    table = literal_assignments(root / 'policies/pi0_family/run_table_variation.py')
    result['table'] = {name: {} for name in table['TABLE_MATERIALS']}
    return result


def resolve(task_id: str, kind: str, preset: str, root=None) -> dict:
    root = source_root(root)
    options = available(task_id, root)
    if kind not in options or preset not in options[kind]:
        raise ValueError(f'Unsupported official variation for {task_id}: {kind}/{preset}; '
                         f'available={list(options.get(kind, {}))}')
    extension = options[kind][preset].get('provider') == 'skillfactory_extension'
    sources = {'initial_pose': ('robolab/core/events/reset_pose.py' if extension
                                else options[kind][preset].get('task_file')),
               'camera': 'policies/pi0_family/run_camera_pose_variation.py',
               'lighting': 'robolab/variations/lighting.py',
               'background': 'robolab/variations/backgrounds.py',
               'table': 'policies/pi0_family/run_table_variation.py'}
    path = sources[kind]
    value = {'kind': kind, 'preset': preset, 'revision': REVISION, 'source_file': path,
             'source_sha256': hashlib.sha256((root / path).read_bytes()).hexdigest(),
             **options[kind][preset]}
    if kind == 'camera':
        settings = literal_assignments(root / path)
        value['cameras'] = {}
        if preset in {'external', 'both'}:
            value['cameras']['agentview'] = settings['CAMERA_POSE_RANGE_EXTERNAL']
        if preset in {'wrist', 'both'}:
            value['cameras']['wrist'] = settings['CAMERA_POSE_RANGE_WRIST']
    # Normalize tuple ranges to JSON types so resume compares exact configurations.
    import json
    return json.loads(json.dumps(value))


def validate(task_id: str, value: dict, root=None) -> dict:
    if not isinstance(value, dict) or 'kind' not in value or 'preset' not in value:
        raise ValueError('Exactly one official variation with kind/preset is required')
    expected = resolve(task_id, value['kind'], value['preset'], root)
    if value != expected:
        raise ValueError('Official variation provenance or settings do not match the pinned source')
    return expected


def configure_initial_pose(config, variation):
    """Extend a task using the pinned upstream reset event and unchanged scoring."""
    if variation.get('provider') != 'skillfactory_extension':
        return
    from isaaclab.managers import EventTermCfg
    from robolab.core.events.reset_pose import reset_pose_uniform

    config.events.randomize_init_pose = EventTermCfg(
        func=reset_pose_uniform, mode='reset', params={
            'pose_range': variation['pose_range'], 'velocity_range': {},
            'asset_cfg': variation['assets'], 'reset_to_default_otherwise': True,
            'use_collision_check': variation['use_collision_check'],
        })


def configure_task(task: dict, variation: dict, root=None) -> dict:
    result = deepcopy(task)
    result['environment'].pop('reset_variation', None)
    result['environment']['official_variation'] = validate(task['id'], variation, root)
    return result


def table_material(value: dict, root=None):
    """Reuse only the exact upstream helper, excluding its CLI and AppLauncher."""
    import omni.usd
    root = source_root(root)
    tree = ast.parse((root / value['source_file']).read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == 'change_table_material')
    namespace = {'omni': __import__('omni')}
    exec(compile(ast.Module(body=[function], type_ignores=[]), value['source_file'], 'exec'), namespace)
    if not namespace['change_table_material'](value['preset']):
        raise RuntimeError('Official table variation could not find the table/material in this task')
