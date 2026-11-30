"""Pinned source, isolated dependencies and permission-respecting weight download."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import venv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cap_policy import PROJECT_ROOT
from skillfactory.tools.sam3 import MODEL_ID, MODEL_REVISION, SOURCE_REVISION
from skillfactory.tools.sam3_backend import CHECKPOINT, MODEL_DIR, PYTHON, SAM3_ROOT, SOURCE_DIR

REQUIREMENTS = PROJECT_ROOT / 'external_tools/SAM3.requirements.txt'
# The public mirror has exactly the same LFS digest as the pinned Meta/HF file.
MODELSCOPE_REVISION = 'f8ee5d16d5c30d0e87b1d22cbd358ce97761df56'
CHECKPOINT_SHA256 = '9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e'
CHECKPOINT_SIZE = 3450062241
LICENSE_SHA256 = 'bec48f70bd37bf8280a9d1ebf01642d26086f6122ba735baa08fe03c5a6e7448'
DOWNLOAD_CHUNK_SIZE = 32 * 1024 * 1024
SOURCE_URL = 'https://github.com/facebookresearch/sam3.git'


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare_source(url, environment):
    """Fetch only the pinned commit; an interrupted initial fetch can be retried."""
    SOURCE_DIR.parent.mkdir(parents=True, exist_ok=True)
    if not SOURCE_DIR.exists():
        subprocess.run(['git', 'init', str(SOURCE_DIR)], check=True, env=environment)
    if not (SOURCE_DIR / '.git').exists():
        raise RuntimeError(f'Existing SAM3 source is not a Git checkout: {SOURCE_DIR}')
    head = subprocess.run(['git', '-C', str(SOURCE_DIR), 'rev-parse', '--verify', 'HEAD'],
                          capture_output=True, text=True, env=environment, check=False)
    if head.returncode:
        subprocess.run(['git', '-C', str(SOURCE_DIR), 'fetch', '--depth', '1', url,
                        SOURCE_REVISION], check=True, env=environment)
        subprocess.run(['git', '-C', str(SOURCE_DIR), 'checkout', '--detach', SOURCE_REVISION],
                       check=True, env=environment)
    actual = subprocess.check_output(
        ['git', '-C', str(SOURCE_DIR), 'rev-parse', 'HEAD'], text=True, env=environment).strip()
    if actual != SOURCE_REVISION:
        raise RuntimeError(f'Existing SAM3 source preserved; expected {SOURCE_REVISION}, found {actual}')


def check_installation(environment, *, cpu=False):
    """Check local dependencies, source identity and weights without starting a service."""
    required = (PYTHON, SOURCE_DIR / 'sam3/model_builder.py', CHECKPOINT,
                MODEL_DIR / 'deployment.json', MODEL_DIR / 'LICENSE')
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError('SAM3 installation is incomplete: ' + ', '.join(missing))
    manifest = json.loads((MODEL_DIR / 'deployment.json').read_text())
    actual = subprocess.check_output(['git', '-C', str(SOURCE_DIR), 'rev-parse', 'HEAD'],
                                     text=True, env=environment).strip()
    if (actual, manifest.get('source_revision'), manifest.get('model'), manifest.get('model_revision')) != (
            SOURCE_REVISION, SOURCE_REVISION, MODEL_ID, MODEL_REVISION):
        raise RuntimeError('SAM3 source/model version mismatch; use the pinned installation')
    if (CHECKPOINT.stat().st_size != CHECKPOINT_SIZE or fingerprint(CHECKPOINT) != CHECKPOINT_SHA256
            or manifest.get('sha256', {}).get('sam3.pt') != CHECKPOINT_SHA256):
        raise RuntimeError('SAM3 checkpoint checksum/size mismatch; rerun the weight download')
    if fingerprint(MODEL_DIR / 'LICENSE') != LICENSE_SHA256:
        raise RuntimeError('SAM3 LICENSE checksum mismatch; rerun the weight download')
    # Avoid finding the main editable project's egg-info via PYTHONPATH during pip check.
    subprocess.run([str(PYTHON), '-m', 'pip', 'check'],
                   check=True, env={**environment, 'PYTHONPATH': ''})
    device = 'cpu' if cpu else environment.get('CAP_SAM3_DEVICE', 'cuda:0')
    subprocess.run([str(PYTHON), '-c',
                    ('import json, sys, torch; '
                    'from sam3.model_builder import build_sam3_image_model; '
                    'from sam3.model.sam3_image_processor import Sam3Processor; '
                    'from skillfactory.tools.sam3_backend import Sam3Backend; '
                    'from skillfactory.tools.server import create_app; '
                    'device = torch.device(sys.argv[1]); '
                    '__import__("skimage.measure") if device.type == "cpu" else None; '
                    'torch.empty(1, device=device); '
                    'print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda, '
                    '"device": str(device), "imports": "OK"}))'), device],
                   check=True, env=environment)
    print('SAM3 installation checks passed. Start serve-sam3 for model loading, warmup and /health.')


def download_public_file(url, destination, *, sha256, size):
    """Resume into a partial file, then verify before making it available."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if (destination.is_file() and destination.stat().st_size == size
            and fingerprint(destination) == sha256):
        return
    partial = destination.with_name(destination.name + '.partial')
    if partial.is_file() and partial.stat().st_size >= size:
        if partial.stat().st_size == size and fingerprint(partial) == sha256:
            partial.replace(destination)
            return
        partial.unlink()
    if size >= 4 * DOWNLOAD_CHUNK_SIZE:
        # Independent ranges avoid a multi-GB transfer depending on one CDN connection.
        parts_dir = destination.with_name(destination.name + '.parts')
        parts_dir.mkdir(exist_ok=True)
        offset = partial.stat().st_size if partial.exists() else 0
        ranges = [(start, min(start + DOWNLOAD_CHUNK_SIZE, size) - 1)
                  for start in range(offset, size, DOWNLOAD_CHUNK_SIZE)]

        def fetch(bounds):
            start, end = bounds
            part = parts_dir / f'{start}-{end}'
            if not part.exists() or part.stat().st_size != end - start + 1:
                subprocess.run(
                    ['curl', '--fail', '--location', '--silent', '--show-error', '--retry', '3',
                     '--retry-all-errors', '--retry-delay', '2',
                     '--connect-timeout', '20', '--max-time', '900', '--range', f'{start}-{end}',
                     '--output', str(part), url], check=True)
            if part.stat().st_size != end - start + 1:
                part.unlink()
                raise RuntimeError(f'Unexpected download range length: {start}-{end}')

        # Consume in byte order so an interrupted assembly remains a resumable prefix.
        with ThreadPoolExecutor(max_workers=8) as pool, partial.open('ab') as output:
            for index, (bounds, _) in enumerate(zip(ranges, pool.map(fetch, ranges)), 1):
                part = parts_dir / f'{bounds[0]}-{bounds[1]}'
                with part.open('rb') as stream:
                    shutil.copyfileobj(stream, output)
                output.flush()
                part.unlink()
                print(f'{destination.name}: {output.tell()}/{size} bytes '
                      f'({index}/{len(ranges)} chunks assembled)', flush=True)
        shutil.rmtree(parts_dir)
    else:
        subprocess.run(['curl', '--fail', '--location', '--retry', '3', '--retry-all-errors',
                        '--retry-delay', '2', '--continue-at', '-',
                        '--connect-timeout', '20', '--output', str(partial), url], check=True)
    if partial.stat().st_size != size or fingerprint(partial) != sha256:
        partial.unlink()
        raise RuntimeError(f'Weight download checksum/size mismatch: {destination.name}')
    partial.replace(destination)


def download(checkpoint=None, *, model_source='huggingface'):

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    marker = MODEL_DIR / 'deployment.json'
    # Never keep an old ready marker when a download/copy fails halfway through.
    marker.unlink(missing_ok=True)
    if checkpoint is not None:
        source = Path(checkpoint).resolve(strict=True)
        if source.stat().st_size != CHECKPOINT_SIZE or fingerprint(source) != CHECKPOINT_SHA256:
            raise RuntimeError('SAM3 checkpoint does not match the pinned official SHA-256/size')
        license_source = source.with_name('LICENSE')
        if not license_source.is_file() or fingerprint(license_source) != LICENSE_SHA256:
            raise RuntimeError('Place the official model LICENSE beside the local sam3.pt before importing')
        if source != CHECKPOINT.resolve():
            shutil.copyfile(source, CHECKPOINT)
        if license_source != (MODEL_DIR / 'LICENSE').resolve():
            shutil.copyfile(license_source, MODEL_DIR / 'LICENSE')
        origin = 'user-supplied sam3.pt; validated against pinned official SHA-256'
        provider_revision = None
    elif model_source == 'modelscope':
        origin = f'https://modelscope.cn/models/{MODEL_ID}/resolve/{MODELSCOPE_REVISION}'
        download_public_file(f'{origin}/sam3.pt', CHECKPOINT,
                             sha256=CHECKPOINT_SHA256, size=CHECKPOINT_SIZE)
        download_public_file(f'{origin}/LICENSE', MODEL_DIR / 'LICENSE',
                             sha256=LICENSE_SHA256, size=7352)
        provider_revision = MODELSCOPE_REVISION
    elif model_source == 'huggingface':
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import GatedRepoError

        try:
            hf_hub_download(MODEL_ID, filename='sam3.pt', revision=MODEL_REVISION,
                            local_dir=str(MODEL_DIR))
        except GatedRepoError:
            raise SystemExit(
                'SAM3 weights are gated. Request access at https://huggingface.co/facebook/sam3 '
                'and authenticate with `external_tools/SAM3/.venv/bin/hf auth login`, then rerun '
                'with --download-only. Alternatively select the public mirror with '
                '--download-only --model-source modelscope. No deployment marker was created.') from None
        hf_hub_download(MODEL_ID, filename='LICENSE', revision=MODEL_REVISION,
                        local_dir=str(MODEL_DIR))
        origin = f'{MODEL_ID}@{MODEL_REVISION}/sam3.pt'
        provider_revision = MODEL_REVISION
    else:
        raise ValueError(f'Unknown SAM3 weight source: {model_source}')
    digest = fingerprint(CHECKPOINT)
    if CHECKPOINT.stat().st_size != CHECKPOINT_SIZE or digest != CHECKPOINT_SHA256:
        raise RuntimeError('SAM3 checkpoint does not match the pinned official SHA-256/size')
    if fingerprint(MODEL_DIR / 'LICENSE') != LICENSE_SHA256:
        raise RuntimeError('SAM3 LICENSE does not match the pinned official SHA-256')
    manifest = {'model': MODEL_ID, 'model_revision': MODEL_REVISION,
                'source_revision': SOURCE_REVISION, 'origin': origin,
                'download_provider': 'local' if checkpoint else model_source,
                'download_revision': provider_revision, 'sha256': {'sam3.pt': digest}}
    pending_marker = marker.with_suffix('.json.partial')
    pending_marker.write_text(json.dumps(manifest, indent=2) + '\n')
    pending_marker.replace(marker)
    print(f'SAM3 weights installed: {CHECKPOINT}; first use loads and warms the interactive model.')


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true',
                        help='Install source/dependencies without gated weights; NOT ready for inference')
    parser.add_argument('--download-only', action='store_true')
    parser.add_argument('--checkpoint', type=Path, help='Already authorized official sam3.pt')
    parser.add_argument('--model-source', choices=('huggingface', 'modelscope'),
                        default='huggingface', help='Weight provider; both must match the official SHA-256')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--blackwell', action='store_true',
                        help='Use PyTorch 2.11 / CUDA 13.0 for Blackwell GPUs')
    parser.add_argument('--source-url', default=SOURCE_URL,
                        help='Official Git URL or a trusted mirror containing the pinned source commit')
    parser.add_argument('--check', action='store_true',
                        help='Check installed files, hashes, dependencies and device; no downloads')
    args = parser.parse_args(argv)
    if args.cpu and args.blackwell:
        parser.error('--cpu and --blackwell cannot be combined')
    if args.prepare_only and (args.download_only or args.checkpoint):
        parser.error('--prepare-only cannot be combined with weight download/copy')
    if args.check and (args.prepare_only or args.download_only or args.checkpoint):
        parser.error('--check cannot be combined with installation/download options')
    from cap_policy.robotics.capabilities import ensure_external_tool_registered

    ensure_external_tool_registered('sam3')
    environment = {**os.environ, 'PYTHONPATH': str(PROJECT_ROOT / 'src')}
    # httpx does not recognize the old socks:// spelling used by some shells.
    for name in ('ALL_PROXY', 'all_proxy'):
        value = environment.get(name, '')
        if value.startswith('socks://'):
            environment[name] = 'socks5://' + value.removeprefix('socks://')
    os.environ.update({key: environment[key] for key in ('ALL_PROXY', 'all_proxy')
                       if key in environment})
    required_commands = ['git'] if args.check else (
        [] if args.download_only else ['git'])
    if not args.check and not args.prepare_only and not args.checkpoint and args.model_source == 'modelscope':
        required_commands.append('curl')
    for command in required_commands:
        if shutil.which(command) is None:
            parser.error(f'{command} is required; install it before running SAM3 setup')
    if args.check:
        check_installation(environment, cpu=args.cpu)
        return
    if args.download_only:
        if Path(sys.prefix).resolve() != PYTHON.parent.parent.resolve():
            if not PYTHON.is_file():
                parser.error('Prepare the standalone environment first (omit --download-only)')
            command = [str(PYTHON), '-m', 'skillfactory.tools.sam3_setup', '--download-only',
                       '--model-source', args.model_source]
            if args.checkpoint:
                command += ['--checkpoint', str(args.checkpoint.resolve())]
            result = subprocess.run(command, env=environment, check=False)
            if result.returncode:
                raise SystemExit(result.returncode)
        else:
            download(args.checkpoint, model_source=args.model_source)
        return
    prepare_source(args.source_url, environment)
    if not PYTHON.exists():
        venv.EnvBuilder(with_pip=True).create(PYTHON.parent.parent)
    pip = [str(PYTHON), '-m', 'pip', '--cache-dir', str(SAM3_ROOT / 'wheels')]
    from skillfactory.tools.dependencies import inference_requirements, torch_builds

    packages, torch_variant = torch_builds(cpu=args.cpu, blackwell=args.blackwell)
    requirements = inference_requirements(REQUIREMENTS, SAM3_ROOT, blackwell=args.blackwell)
    subprocess.run(pip + ['install', *packages,
                          'numpy==1.26.4', 'pillow==11.3.0', '--index-url',
                          'https://download.pytorch.org/whl/' + torch_variant],
                   check=True, env=environment)
    subprocess.run(pip + ['install', '-r', str(requirements)], check=True, env=environment)
    subprocess.run(pip + ['install', '--no-deps', '-e', str(SOURCE_DIR)],
                   check=True, env=environment)
    subprocess.run(pip + ['check'], check=True, env={**environment, 'PYTHONPATH': ''})
    subprocess.run([str(PYTHON), '-c', ('from sam3.model_builder import build_sam3_image_model; '
                    'from sam3.model.sam3_image_processor import Sam3Processor; '
                    'print("Official SAM3 interactive imports OK")')], check=True, env=environment)
    installed = subprocess.check_output(pip + ['freeze', '--all'], text=True, env=environment)
    (SAM3_ROOT / 'requirements.installed.txt').write_text(installed)
    if args.prepare_only:
        print('SAM3 source and environment prepared. Weights missing: inference is NOT ready.')
        return
    command = [str(PYTHON), '-m', 'skillfactory.tools.sam3_setup', '--download-only',
               '--model-source', args.model_source]
    if args.checkpoint:
        command += ['--checkpoint', str(args.checkpoint.resolve())]
    result = subprocess.run(command, env=environment, check=False)
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
