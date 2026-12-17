"""Fetch the pinned RoboDojo source and simulation assets, without demonstrations."""
from __future__ import annotations

import argparse
import errno
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from cap_policy import PROJECT_ROOT
from jev_robot.robodojo import ASSET_REVISION, SOURCE_REVISION, local_paths


def git(root, *args, capture=False):
    return subprocess.run(['git', '-C', str(root), *args], check=True, text=True,
                          stdout=subprocess.PIPE if capture else None).stdout


def pin(root, url, revision):
    if not (root / '.git').exists():
        root.mkdir(parents=True, exist_ok=True)
        git(root, 'init')
        git(root, 'remote', 'add', 'origin', url)
    head = subprocess.run(['git', '-C', str(root), 'rev-parse', '--verify', 'HEAD'],
                          capture_output=True, text=True)
    if head.returncode:
        git(root, 'fetch', '--depth=1', 'origin', revision)
        git(root, '-c', 'filter.lfs.smudge=', '-c', 'filter.lfs.process=',
            '-c', 'filter.lfs.required=false', 'checkout', '--detach', revision)
    elif head.stdout.strip() != revision:
        raise RuntimeError(f'Expected {revision} in {root}; existing checkout left unchanged')


def place(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    scratch = destination.with_name(f'.{destination.name}.{os.getpid()}.partial')
    try:
        try:
            os.link(source, scratch)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            shutil.copyfile(source, scratch)
        os.replace(scratch, destination)
    finally:
        scratch.unlink(missing_ok=True)


def materialize(cache, assets):
    files = json.loads(git(cache, 'lfs', 'ls-files', '--include=Assets/**', '--json', capture=True))['files']
    if not files:
        raise RuntimeError('No RoboDojo evaluation assets in the pinned checkout')
    names = set()
    installed = total_bytes = 0
    for file in files:
        name, oid, size = file['name'], file['oid'], file['size']
        names.add(name)
        destination = assets / Path(name).relative_to('Assets')
        if not destination.is_file() or destination.stat().st_size != size:
            local = cache / '.git/lfs/objects' / oid[:2] / oid[2:4] / oid
            if not local.is_file() or local.stat().st_size != size:
                continue
            place(local, destination)
        installed += 1
        total_bytes += size
    for name in git(cache, 'ls-files', '-z', 'Assets', capture=True).split('\0'):
        if name and name not in names:
            destination = assets / Path(name).relative_to('Assets')
            if not destination.exists():
                place(cache / name, destination)
    print(f'RoboDojo: {installed}/{len(files)} LFS assets installed ({total_bytes / 1e9:.2f} GB).', flush=True)
    return installed == len(files)


def install_assets(source, cache, assets):
    complete = materialize(cache, assets)
    link = source / 'Assets'
    if link.parent.is_dir() and assets.is_dir() and not link.exists():
        if link.is_symlink():
            link.unlink()
        link.symlink_to(os.path.relpath(assets, link.parent), target_is_directory=True)
    if (assets / 'Robots/x5/curobo_tmp.yml').is_file() and not (assets / 'Robots/x5/curobo.yml').is_file():
        subprocess.run([sys.executable, str(source / 'utils/update_embodiment_config_path.py')],
                       cwd=assets.parent, check=True)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--materialize-only', action='store_true', help='Use existing downloads; do not access the network')
    args = parser.parse_args()
    source, assets, _ = local_paths()
    cache = PROJECT_ROOT / '.artifacts/robodojo-asset-git'
    if not args.materialize_only:
        pin(source, 'https://github.com/RoboDojo-Benchmark/RoboDojo.git', SOURCE_REVISION)
        git(source, 'submodule', 'update', '--init', '--depth=1')
        cache.mkdir(parents=True, exist_ok=True)
        if not (cache / '.git').exists():
            git(cache, 'init')
            git(cache, 'sparse-checkout', 'set', 'Assets')
            git(cache, 'remote', 'add', 'origin', 'https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo')
        git(cache, 'lfs', 'install', '--local', '--skip-smudge')
        pin(cache, 'https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo', ASSET_REVISION)
    complete = install_assets(source, cache, assets)
    if complete or args.materialize_only:
        return
    command = ['git', '-C', str(cache), '-c', 'lfs.concurrenttransfers=24', 'lfs', 'fetch',
               '--include=Assets/**', 'origin', ASSET_REVISION]
    with subprocess.Popen(command) as fetch:
        try:
            while True:
                try:
                    returncode = fetch.wait(timeout=90)
                    break
                except subprocess.TimeoutExpired:
                    install_assets(source, cache, assets)
        finally:
            if fetch.poll() is None:
                fetch.terminate()
    if not install_assets(source, cache, assets) or returncode:
        raise RuntimeError('Some RoboDojo assets are missing. Re-run setup to resume.')


if __name__ == '__main__':
    main()
