"""Fetch pinned official resources, apply the reviewed robosuite 1.5 API port.

Run with the project venv, after pip install -e '.[sim,benchmark]'.
Installs only the runtime resources required by this project.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess

from cap_policy.runtime.libero_benchmark import (
    CATALOG_PATH,
    PROJECT_ROOT,
    RESOURCE_ROOT,
    REVISION,
    SOURCE_ROOT,
    SUITE_LABELS,
    SUITES,
    evaluation_step_limit,
    load_initial_states,
)


def main():
    SOURCE_ROOT.parent.mkdir(parents=True, exist_ok=True)
    if not SOURCE_ROOT.exists():
        subprocess.run(['git', 'init', str(SOURCE_ROOT)], check=True)
        subprocess.run(['git', '-C', str(SOURCE_ROOT), 'remote', 'add', 'origin',
                        'https://github.com/Lifelong-Robot-Learning/LIBERO.git'], check=True)
        subprocess.run(['git', '-C', str(SOURCE_ROOT), 'fetch', '--depth', '1', 'origin',
                        REVISION], check=True)
        subprocess.run(['git', '-C', str(SOURCE_ROOT), 'checkout', '--detach', REVISION], check=True)
    actual = subprocess.check_output(['git', '-C', str(SOURCE_ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != REVISION:
        raise RuntimeError(f'LIBERO checkout must be {REVISION}; existing {actual} preserved')
    patch = PROJECT_ROOT / 'benchmarks/patches/libero-robosuite-1.5.patch'
    command = ['git', '-C', str(SOURCE_ROOT), 'apply']
    if subprocess.run(command + ['--reverse', '--check', str(patch)], capture_output=True, check=False).returncode:
        subprocess.run(command + ['--check', str(patch)], check=True)
        subprocess.run(command + [str(patch)], check=True)
    config_dir = PROJECT_ROOT / 'benchmarks/local/libero_config'
    config_dir.mkdir(parents=True, exist_ok=True)
    datasets = PROJECT_ROOT / 'benchmarks/local/datasets'
    datasets.mkdir(parents=True, exist_ok=True)
    # JSON is a YAML subset, accepted by the official LIBERO config reader.
    (config_dir/'config.yaml').write_text(json.dumps({
        'benchmark_root': str(RESOURCE_ROOT), 'bddl_files': str(RESOURCE_ROOT/'bddl_files'),
        'init_states': str(RESOURCE_ROOT/'init_files'), 'assets': str(RESOURCE_ROOT/'assets'),
        'datasets': str(datasets),
    }, indent=2))
    tree = ast.parse((RESOURCE_ROOT/'benchmark/libero_suite_task_map.py').read_text())
    task_map = ast.literal_eval(tree.body[0].value)
    tasks = []
    for suite in SUITES:
        max_steps = evaluation_step_limit(suite)
        for index, name in enumerate(task_map[suite]):
            bddl = RESOURCE_ROOT/'bddl_files'/suite/f'{name}.bddl'
            init = RESOURCE_ROOT/'init_files'/suite/f'{name}.pruned_init'
            states = load_initial_states(init)
            text = bddl.read_text()
            language = re.search(r'\(:language\s+([^)]*)\)', text).group(1).strip()
            scene = re.search(r'\(problem\s+([^)]*)\)', text).group(1).lower()
            category = ('多步组合' if 'open' in name and 'put' in name else
                        '开关操作' if name.startswith(('open_', 'turn_')) else
                        '推动' if name.startswith('push_') else '拾取放置')
            tasks.append({
                'id': f'{suite}/{index}', 'suite': suite, 'suite_index': index,
                'suite_label': SUITE_LABELS[suite],
                'task_name': name, 'title': f'{SUITE_LABELS[suite]} {index:02d} · {language}',
                'description': language, 'language': language, 'category': category,
                'default_seed': 7, 'default_init_state_id': 0, 'init_state_count': len(states),
                'max_steps': max_steps,
                'success_description': '官方 BDDL 目标谓词；仅程序结束后的独立评测可访问。',
                'environment': {'adapter': 'libero', 'suite': suite, 'task_name': name,
                                'scene': scene, 'init_state_id': 0},
                'robot': 'Panda', 'requires_program': True,
                'demo_program': None, 'camera_name': 'agentview',
                'resource_hashes': {'bddl_sha256': hashlib.sha256(bddl.read_bytes()).hexdigest(),
                                    'init_sha256': hashlib.sha256(init.read_bytes()).hexdigest()},
            })
    CATALOG_PATH.write_text(json.dumps({'revision': REVISION, 'profile': 'libero-modern-1',
                                       'tasks': tasks}, ensure_ascii=False, indent=2)+'\n')
    (SOURCE_ROOT/'.cap_policy_install.json').write_text(json.dumps({
        'revision': REVISION, 'patch_sha256': hashlib.sha256(patch.read_bytes()).hexdigest(),
        'profile': 'libero-modern-1',
    }, indent=2)+'\n')
    print(f'LIBERO ready: {len(tasks)} tasks, {sum(t["init_state_count"] for t in tasks)} initial states')


if __name__ == '__main__':
    main()
