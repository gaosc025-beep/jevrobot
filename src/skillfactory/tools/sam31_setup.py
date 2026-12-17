"""Pinned SAM3.1 source, CUDA environment, and verified public model weights."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

from cap_policy import PROJECT_ROOT
from skillfactory.tools.sam31 import MODEL_ID, MODEL_REVISION, SOURCE_REVISION
from skillfactory.tools.sam31_backend import CHECKPOINT, MODEL_DIR, PYTHON, SAM31_ROOT, SOURCE_DIR

REQUIREMENTS = PROJECT_ROOT / 'external_tools/SAM3.1.requirements.txt'
MIRROR_REVISION = '616acbee0b9ed4177f1f389e3c13594a0a1f6398'
CHECKPOINT_SHA256 = '0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6'
CHECKPOINT_SIZE = 3502755717
LICENSE_SHA256 = 'bec48f70bd37bf8280a9d1ebf01642d26086f6122ba735baa08fe03c5a6e7448'
SOURCE_URL = 'https://github.com/facebookresearch/sam3.git'


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare_source(environment):
    SOURCE_DIR.parent.mkdir(parents=True, exist_ok=True)
    if not SOURCE_DIR.exists():
        subprocess.run(['git', 'init', str(SOURCE_DIR)], check=True, env=environment)
    if not (SOURCE_DIR / '.git').exists():
        raise RuntimeError(f'Existing SAM3.1 source is not a Git checkout: {SOURCE_DIR}')
    head = subprocess.run(['git', '-C', str(SOURCE_DIR), 'rev-parse', '--verify', 'HEAD'],
                          capture_output=True, text=True, env=environment, check=False)
    if head.returncode:
        subprocess.run(['git', '-C', str(SOURCE_DIR), 'fetch', '--depth', '1', SOURCE_URL,
                        SOURCE_REVISION], check=True, env=environment)
        subprocess.run(['git', '-C', str(SOURCE_DIR), 'checkout', '--detach', SOURCE_REVISION],
                       check=True, env=environment)
    actual = subprocess.check_output(['git', '-C', str(SOURCE_DIR), 'rev-parse', 'HEAD'],
                                     text=True, env=environment).strip()
    if actual != SOURCE_REVISION:
        raise RuntimeError(f'Existing SAM3.1 source preserved; expected {SOURCE_REVISION}, found {actual}')


def download(model_source='modelscope'):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_DIR / 'deployment.json').unlink(missing_ok=True)
    if model_source == 'huggingface':
        from huggingface_hub import hf_hub_download
        try:
            checkpoint = hf_hub_download(MODEL_ID, filename='sam3.1_multiplex.pt',
                                         revision=MODEL_REVISION, local_dir=str(MODEL_DIR))
            license_path = hf_hub_download(MODEL_ID, filename='LICENSE',
                                           revision=MODEL_REVISION, local_dir=str(MODEL_DIR))
        except Exception as exc:
            raise RuntimeError('SAM3.1 Hugging Face weights are gated; request access and authenticate, '
                                'or rerun with --model-source modelscope.') from exc
        if Path(checkpoint).resolve() != CHECKPOINT.resolve():
            shutil.copyfile(checkpoint, CHECKPOINT)
        if Path(license_path).resolve() != (MODEL_DIR / 'LICENSE').resolve():
            shutil.copyfile(license_path, MODEL_DIR / 'LICENSE')
        provider_revision = MODEL_REVISION
    elif model_source == 'modelscope':
        base = f'https://modelscope.cn/models/facebook/sam3.1/resolve/{MIRROR_REVISION}'
        def fetch(path, digest, size):
            if path.is_file() and path.stat().st_size == size and fingerprint(path) == digest:
                return
            if shutil.which('wget') is None:
                raise RuntimeError('wget is required for the public ModelScope weight download')
            partial = path.with_suffix(path.suffix + '.partial')
            if partial.exists() and partial.stat().st_size >= size and fingerprint(partial) != digest:
                partial.unlink()
            if not partial.is_file() or partial.stat().st_size != size:
                subprocess.run(['wget', '--no-verbose', '--continue', '--timeout=30', '--tries=4',
                                '--output-document', str(partial), f'{base}/{path.name}'], check=True)
            if partial.stat().st_size != size or fingerprint(partial) != digest:
                raise RuntimeError(f'SAM3.1 {path.name} failed the official SHA-256/size verification')
            partial.replace(path)

        fetch(CHECKPOINT, CHECKPOINT_SHA256, CHECKPOINT_SIZE)
        fetch(MODEL_DIR / 'LICENSE', LICENSE_SHA256, 7352)
        provider_revision = MIRROR_REVISION
    else:
        raise ValueError(f'Unknown SAM3.1 weight source: {model_source}')
    if CHECKPOINT.stat().st_size != CHECKPOINT_SIZE or fingerprint(CHECKPOINT) != CHECKPOINT_SHA256:
        raise RuntimeError('SAM3.1 checkpoint failed the official SHA-256/size verification')
    if fingerprint(MODEL_DIR / 'LICENSE') != LICENSE_SHA256:
        raise RuntimeError('SAM3.1 LICENSE failed the official SHA-256 verification')
    manifest = {'model': MODEL_ID, 'model_revision': MODEL_REVISION,
                'source_revision': SOURCE_REVISION, 'checkpoint': CHECKPOINT.name,
                'provider': model_source, 'provider_revision': provider_revision,
                'sha256': {CHECKPOINT.name: CHECKPOINT_SHA256}}
    (MODEL_DIR / 'deployment.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Verified SAM3.1 weights installed at {CHECKPOINT}')


def check_installation(environment, *, build_model=False):
    required = (PYTHON, SOURCE_DIR / 'sam3/model_builder.py', CHECKPOINT,
                MODEL_DIR / 'deployment.json', MODEL_DIR / 'LICENSE')
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError('SAM3.1 installation is incomplete: ' + ', '.join(missing))
    manifest = json.loads((MODEL_DIR / 'deployment.json').read_text())
    actual = subprocess.check_output(['git', '-C', str(SOURCE_DIR), 'rev-parse', 'HEAD'],
                                     text=True, env=environment).strip()
    if (actual, manifest.get('model'), manifest.get('model_revision'),
            manifest.get('source_revision')) != (SOURCE_REVISION, MODEL_ID, MODEL_REVISION, SOURCE_REVISION):
        raise RuntimeError('SAM3.1 source/model version mismatch')
    if CHECKPOINT.stat().st_size != CHECKPOINT_SIZE or fingerprint(CHECKPOINT) != CHECKPOINT_SHA256:
        raise RuntimeError('SAM3.1 checkpoint checksum/size mismatch')
    if fingerprint(MODEL_DIR / 'LICENSE') != LICENSE_SHA256:
        raise RuntimeError('SAM3.1 LICENSE checksum mismatch')
    subprocess.run([str(PYTHON), '-m', 'pip', 'check'], check=True,
                   env={**environment, 'PYTHONPATH': ''})
    source = ('import torch; from sam3.model_builder import build_sam3_multiplex_video_predictor; '
              'assert torch.cuda.is_available(); '
              'print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); ')
    if build_model:
        source += ('from skillfactory.tools.sam31_backend import Sam31Backend; '
                   'backend = Sam31Backend(); print("SAM3.1 model load OK"); '
                   'del backend')
    else:
        source += 'print("SAM3.1 imports and CUDA OK")'
    subprocess.run([str(PYTHON), '-c', source], check=True, env=environment)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--download-only', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--build-model', action='store_true',
                        help='Load the full checkpoint during --check')
    parser.add_argument('--model-source', choices=('huggingface', 'modelscope'),
                        default='modelscope')
    parser.add_argument('--blackwell', action='store_true',
                        help='Install PyTorch 2.11 with CUDA 13.0 for Blackwell GPUs')
    args = parser.parse_args(argv)
    if args.check and (args.prepare_only or args.download_only):
        parser.error('--check cannot be combined with installation options')
    environment = {**os.environ, 'PYTHONPATH': str(PROJECT_ROOT / 'src')}
    if args.check:
        check_installation(environment, build_model=args.build_model)
        return
    if args.download_only:
        if Path(sys.prefix).resolve() != PYTHON.parent.parent.resolve():
            subprocess.run([str(PYTHON), '-m', 'skillfactory.tools.sam31_setup',
                            '--download-only', '--model-source', args.model_source],
                           check=True, env=environment)
        else:
            download(args.model_source)
        return
    prepare_source(environment)
    if not PYTHON.exists():
        venv.EnvBuilder(with_pip=True).create(PYTHON.parent.parent)
    pip = [str(PYTHON), '-m', 'pip', 'install']
    torch_variant = 'cu130' if args.blackwell else 'cu128'
    torch_version = '2.11.0' if args.blackwell else '2.10.0'
    vision_version = '0.26.0' if args.blackwell else '0.25.0'
    subprocess.run(pip + [f'torch=={torch_version}', f'torchvision=={vision_version}',
                          '--index-url', f'https://download.pytorch.org/whl/{torch_variant}'],
                   check=True, env=environment)
    subprocess.run(pip + ['-r', str(REQUIREMENTS)], check=True, env=environment)
    subprocess.run(pip + ['--no-deps', '-e', str(SOURCE_DIR)], check=True, env=environment)
    if args.prepare_only:
        print('SAM3.1 source and environment prepared. Weights remain required for inference.')
        return
    download(args.model_source)
    check_installation(environment)


if __name__ == '__main__':
    main()
