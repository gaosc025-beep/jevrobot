"""Explicit Blackwell dependency profile for isolated perception environments."""
from pathlib import Path


def torch_builds(*, cpu=False, blackwell=False):
    if cpu and blackwell:
        raise ValueError('--cpu and --blackwell cannot be combined')
    variant = 'cpu' if cpu else ('cu130' if blackwell else 'cu126')
    torch, vision = ('2.11.0', '0.26.0') if blackwell else ('2.7.1', '0.22.1')
    suffix = '' if blackwell else '+' + variant
    return [f'torch=={torch}{suffix}', f'torchvision=={vision}{suffix}'], variant


def inference_requirements(requirements, root, *, blackwell=False):
    if not blackwell:
        return requirements
    replacements = {'torch==2.7.1': 'torch==2.11.0',
                    'torchvision==0.22.1': 'torchvision==0.26.0',
                    'triton==3.3.1': 'triton==3.6.0'}
    lines = []
    for line in requirements.read_text().splitlines():
        requirement, separator, marker = line.partition(';')
        lines.append(replacements.get(requirement.strip(), requirement) + separator + marker)
    destination = Path(root) / 'requirements.blackwell.txt'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text('\n'.join(lines) + '\n')
    return destination
