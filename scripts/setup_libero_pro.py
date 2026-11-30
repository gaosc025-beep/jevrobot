"""Install pinned upstream PRO runtime and its four pre-generated perturbations.

Use the calibration bundled for the pinned PRO resources.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from cap_policy import PROJECT_ROOT
from cap_policy.runtime import libero_pro as pro
from cap_policy.runtime.libero_benchmark import (
    SOURCE_ROOT as BASE_SOURCE_ROOT,
    SUITE_LABELS,
    evaluation_step_limit,
    load_initial_states,
    resources_available,
)


def download(client, url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        partial = destination.with_suffix(destination.suffix + '.part')
        try:
            with client.stream('GET', url) as response:
                response.raise_for_status()
                with partial.open('wb') as output:
                    for chunk in response.iter_bytes():
                        output.write(chunk)
            partial.replace(destination)
            return
        except (httpx.HTTPError, OSError):
            partial.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def install_source(client):
    marker = pro.SOURCE_ROOT / '.upstream_revision'
    if marker.exists():
        if marker.read_text().strip() != pro.REVISION:
            raise RuntimeError('Existing LIBERO-PRO source version differs; preserved unchanged')
        return
    if pro.SOURCE_ROOT.exists() and any(pro.SOURCE_ROOT.iterdir()):
        actual = subprocess.check_output(
            ['git', '-C', str(pro.SOURCE_ROOT), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != pro.REVISION:
            raise RuntimeError('Existing LIBERO-PRO checkout differs; preserved unchanged')
        return
    archive = PROJECT_ROOT / '.artifacts/downloads' / f'libero-pro-{pro.REVISION}.tar.gz'
    if not archive.exists():
        print('Downloading pinned LIBERO-PRO source and assets...', flush=True)
        download(client, f'https://codeload.github.com/Zxy-MLlab/LIBERO-PRO/tar.gz/{pro.REVISION}', archive)
    pro.SOURCE_ROOT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=pro.SOURCE_ROOT.parent) as temporary:
        staging = Path(temporary)
        with tarfile.open(archive) as source:
            # Never allow archive paths or links to escape the staging directory.
            for member in source.getmembers():
                if (member.issym() or member.islnk() or not (member.isfile() or member.isdir())
                        or not (staging / member.name).resolve().is_relative_to(staging.resolve())):
                    raise ValueError(f'Unsafe upstream archive member: {member.name}')
            source.extractall(staging)
        extracted = staging / f'LIBERO-PRO-{pro.REVISION}'
        (extracted / '.upstream_revision').write_text(pro.REVISION + '\n')
        if pro.SOURCE_ROOT.exists():
            pro.SOURCE_ROOT.rmdir()  # Only the empty destination accepted above.
        shutil.move(str(extracted), pro.SOURCE_ROOT)
    subprocess.run(['git', 'init', str(pro.SOURCE_ROOT)], check=True, capture_output=True)


def build_catalog():
    tree = ast.parse((BASE_SOURCE_ROOT / 'libero/libero/benchmark/libero_suite_task_map.py').read_text())
    task_map = ast.literal_eval(tree.body[0].value)
    entries = []
    for suite, (base, kind) in pro.SUITE_MAP.items():
        resource_suite = f'{base}_{kind}'
        label = f'LIBERO-PRO {SUITE_LABELS[base].removeprefix("LIBERO-")} / {pro.PERTURBATIONS[kind]}'
        for index, name in enumerate(task_map[base]):
            bddl = pro.RESOURCE_ROOT / 'bddl_files' / resource_suite / f'{name}.bddl'
            initial = pro.RESOURCE_ROOT / 'init_files' / resource_suite / f'{name}.pruned_init'
            states = load_initial_states(initial)
            text = bddl.read_text(encoding='utf-8')
            language = re.search(r'\(:language\s+([^)]*)\)', text).group(1).strip()
            scene = re.search(r'\(problem\s+([^)]*)\)', text).group(1).lower()
            entries.append({
                'id': f'{suite}/{index}', 'suite': suite, 'suite_index': index,
                'suite_label': label, 'benchmark': 'libero_pro', 'base_suite': base,
                'perturbation': kind, 'resource_suite': resource_suite,
                'data_revision': pro.DATA_REVISION, 'task_name': name,
                'title': f'{label} {index:02d} - {language}',
                'description': language, 'language': language, 'category': pro.PERTURBATIONS[kind],
                'default_seed': 7, 'default_init_state_id': 0, 'init_state_count': len(states),
                'max_steps': evaluation_step_limit(base),
                'success_description': 'LIBERO-PRO BDDL goal predicates; independent evaluation only.',
                'environment': {'adapter': 'libero', 'suite': suite, 'task_name': name,
                                'scene': scene, 'init_state_id': 0},
                'robot': 'Panda', 'requires_program': True, 'demo_program': None,
                'camera_name': 'agentview',
                'resource_hashes': {'bddl_sha256': hashlib.sha256(bddl.read_bytes()).hexdigest(),
                                    'init_sha256': hashlib.sha256(initial.read_bytes()).hexdigest()},
            })
    return entries


def main():
    if not resources_available():
        raise RuntimeError('Install the base runtime first: .venv/bin/python scripts/setup_libero.py')
    # Direct downloads also work on hosts with unsupported global SOCKS proxy URLs.
    with httpx.Client(follow_redirects=True, timeout=180, trust_env=False) as client:
        install_source(client)
        patch = PROJECT_ROOT / 'benchmarks/patches/libero-robosuite-1.5.patch'
        command = ['git', '-C', str(pro.SOURCE_ROOT), 'apply']
        if subprocess.run(command + ['--reverse', '--check', str(patch)],
                          capture_output=True, check=False).returncode:
            subprocess.run(command + ['--check', str(patch)], check=True)
            subprocess.run(command + [str(patch)], check=True)
        tree = ast.parse((BASE_SOURCE_ROOT / 'libero/libero/benchmark/libero_suite_task_map.py').read_text())
        task_map = ast.literal_eval(tree.body[0].value)
        paths = [Path(folder) / f'{base}_{kind}' / (name + extension)
                 for base, kind in pro.SUITE_MAP.values() for name in task_map[base]
                 for folder, extension in [('bddl_files', '.bddl'), ('init_files', '.pruned_init')]]

        def fetch(path):
            destination = pro.RESOURCE_ROOT / path
            if not destination.exists():
                download(client, f'https://huggingface.co/datasets/{pro.DATA_REPOSITORY}/resolve/'
                         f'{pro.DATA_REVISION}/{path.as_posix()}', destination)

        print(f'Ensuring {len(paths)} pinned BDDL/initial-state resources...', flush=True)
        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(fetch, paths))
    config_dir = PROJECT_ROOT / 'benchmarks/local/libero_pro_config'
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / 'config.yaml').write_text(json.dumps({
        'benchmark_root': str(pro.RESOURCE_ROOT),
        'bddl_files': str(pro.RESOURCE_ROOT / 'bddl_files'),
        'init_states': str(pro.RESOURCE_ROOT / 'init_files'),
        'assets': str(pro.RESOURCE_ROOT / 'assets'),
        'datasets': str(PROJECT_ROOT / 'benchmarks/local/datasets'),
    }, indent=2) + '\n')
    entries = build_catalog()
    metadata = {'revision': pro.REVISION, 'data_revision': pro.DATA_REVISION, 'profile': pro.PROFILE,
                'patch_sha256': hashlib.sha256(patch.read_bytes()).hexdigest()}
    pro.CATALOG_PATH.write_text(json.dumps({**metadata, 'tasks': entries},
                                          ensure_ascii=False, indent=2) + '\n')
    (pro.SOURCE_ROOT / '.cap_policy_install.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'LIBERO-PRO ready: {len(entries)} tasks in {len(pro.SUITES)} suites')


if __name__ == '__main__':
    main()
