"""Pinned benchmark metadata, readable without importing Isaac Lab or torch."""
from __future__ import annotations

import ast
import json
import os
import subprocess
from pathlib import Path

from cap_policy import PACKAGE_ROOT, PROJECT_ROOT
from skillfactory.runtime_profile import DEFAULT_PYTHON, runtime_versions

REPOSITORY = 'https://github.com/NVlabs/RoboLab.git'
REVISION = 'ad45d4f974725d020f82c2b0d77d78533aeba2b3'
ROBO_LAB_VERSION = '0.3.1'
ISAAC_LAB_VERSION = '0.54.2'
CATALOG_PATH = PACKAGE_ROOT / 'assets/robolab_catalog.json'
DEFAULT_SOURCE = PROJECT_ROOT / 'external_tools/source/RoboLab'
DIFFICULTY_LEVELS = ('simple', 'moderate', 'complex')
UPSTREAM_METADATA = Path('robolab/tasks/_metadata/task_metadata.json')


def source_root(value=None) -> Path:
    return Path(value or os.environ.get('ROBOLAB_ROOT') or DEFAULT_SOURCE).expanduser().resolve()


def resolve_python(value=None) -> Path:
    runtime_versions()
    path = Path(value or os.environ.get('ROBOLAB_PYTHON') or DEFAULT_PYTHON).expanduser().absolute()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError('RoboLab Python 缺失：准备 .venv-isaac6 或设置 ROBOLAB_PYTHON；'
                         '参见 config/isaac/ROBOLAB.md')
    return path


def validate_source(value=None) -> Path:
    root = source_root(value)
    try:
        revision = subprocess.check_output(
            ['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError('RoboLab 源码缺失，参见 config/isaac/ROBOLAB.md') from exc
    if revision != REVISION:
        raise ValueError(f'RoboLab revision 不匹配；要求 {REVISION}，实际 {revision}')
    # Tracked changes can silently change benchmark semantics even at the same HEAD.
    # Compare content through Git's LFS clean filter. A status/stat check can
    # temporarily report unchanged, newly hydrated LFS files as modified.
    changes = subprocess.run(['git', '-C', str(root), 'diff', '--quiet', 'HEAD', '--'],
                             check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if changes.returncode:
        raise ValueError('RoboLab 源码有本地修改；请使用干净的固定版本 checkout')
    return root


def build_catalog(root: Path) -> dict:
    """Extract public language/task metadata from trusted source, never execute it."""
    difficulty = {}
    for row in json.loads((root / UPSTREAM_METADATA).read_text()):
        task_file = Path('robolab/tasks') / row['filename']
        if task_file.parent != Path('robolab/tasks/benchmark'):
            continue
        key = (task_file.as_posix(), row['task_name'])
        if key in difficulty or row['difficulty_label'] not in DIFFICULTY_LEVELS:
            raise ValueError(f'Invalid RoboLab difficulty metadata: {key}')
        difficulty[key] = {field: row[field] for field in ('difficulty_label', 'difficulty_score')}

    entries = []
    for path in sorted((root / 'robolab/tasks/benchmark').glob('*.py')):
        tree = ast.parse(path.read_text(), filename=str(path))
        classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
        for node in tree.body:
            if not isinstance(node, ast.ClassDef) or not any(
                isinstance(base, ast.Name) and base.id == 'Task' for base in node.bases
            ):
                continue
            values = {}
            for statement in node.body:
                if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                    key, expression = statement.targets[0], statement.value
                elif isinstance(statement, ast.AnnAssign):
                    key, expression = statement.target, statement.value
                else:
                    continue
                if not isinstance(key, ast.Name) or expression is None:
                    continue
                if key.id in {'instruction', 'attributes', 'episode_length_s'}:
                    values[key.id] = ast.literal_eval(expression)
                if key.id == 'terminations' and isinstance(expression, ast.Name):
                    fields = [target.id for field in classes[expression.id].body
                              if isinstance(field, ast.Assign) for target in field.targets
                              if isinstance(target, ast.Name)]
                    values['success_terms'] = [name for name in fields
                                               if name == 'success' or name.startswith('success_')]
                if key.id == 'scene' and isinstance(expression, ast.Call):
                    values['scene_file'] = ast.literal_eval(expression.args[0])
            instructions = values.get('instruction')
            if isinstance(instructions, str):
                instructions = {'default': instructions}
            if not isinstance(instructions, dict) or not instructions.get('default'):
                raise ValueError(f'{path}: task has no default instruction')
            if not values.get('success_terms'):
                raise ValueError(f'{path}: task has no recognized official success terms')
            task_file = path.relative_to(root).as_posix()
            task_difficulty = difficulty.pop((task_file, node.name), None)
            if task_difficulty is None:
                raise ValueError(f'{path}: missing official difficulty for {node.name}')
            entries.append({
                'task_class': node.name, 'task_file': task_file,
                'instructions': instructions, 'scene_file': values['scene_file'],
                'episode_length_s': values.get('episode_length_s', 60),
                'success_terms': values['success_terms'],
                'attributes': values.get('attributes', []),
                **task_difficulty,
            })
    if difficulty:
        raise ValueError(f'Unmatched RoboLab difficulty metadata: {sorted(difficulty)}')
    names = [entry['task_class'] for entry in entries]
    if not names or len(names) != len(set(names)):
        raise ValueError('Empty or duplicate RoboLab benchmark task catalog')
    return {'schema_version': 1, 'repository': REPOSITORY, 'revision': REVISION,
            'version': ROBO_LAB_VERSION, 'suite': 'RoboLab-120', 'tasks': entries}


def catalog() -> dict:
    value = json.loads(CATALOG_PATH.read_text())
    if value['revision'] != REVISION:
        raise ValueError('RoboLab catalog revision mismatch')
    return value


def benchmark_metadata(entry: dict) -> dict:
    return {**entry, 'suite': 'robolab_' + entry['difficulty_label'], 'revision': REVISION}


def tasks(*, instruction_type='default') -> list[dict]:
    if instruction_type not in {'default', 'specific', 'vague'}:
        raise ValueError('instruction_type must be default, specific or vague')
    result = []
    entries = sorted(catalog()['tasks'], key=lambda entry: DIFFICULTY_LEVELS.index(entry['difficulty_label']))
    for entry in entries:
        benchmark = benchmark_metadata(entry)
        language = entry['instructions'].get(instruction_type, entry['instructions']['default'])
        result.append({
            'id': 'robolab_' + entry['task_class'], 'dataset': 'robolab',
            'title': 'RoboLab · ' + entry['task_class'],
            'description': language, 'language': language, 'robot': 'Franka Panda',
            'default_seed': 7, 'requires_program': True, 'suite': benchmark['suite'],
            'suite_label': 'RoboLab ' + entry['difficulty_label'].title(),
            'camera_name': 'agentview',
            'max_steps': int(entry['episode_length_s'] * 20) + 100,
            'success_description': '按 RoboLab 官方 success / success_* 条件判定，已禁用官方仿真时限。',
            'benchmark': benchmark,
            'environment': {'adapter': 'robolab', 'task_class': entry['task_class'],
                            'instruction_type': instruction_type},
        })
    return result


def task_entry(name: str) -> dict:
    for entry in catalog()['tasks']:
        if entry['task_class'] == name:
            return entry
    raise ValueError(f'Unknown RoboLab benchmark task: {name}')
