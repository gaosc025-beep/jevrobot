"""Isaac 6 runtime shared by RoboLab and standalone simulator workers.

The profile is inherited by simulator subprocesses. Version checks remain exact;
selecting a different interpreter alone never disables them.
"""
from __future__ import annotations

import os
from pathlib import Path

from cap_policy import PROJECT_ROOT

DEFAULT_PYTHON = PROJECT_ROOT / '.venv-isaac6/bin/python'
DEFAULT_ASSET_ROOT = PROJECT_ROOT / '.artifacts/isaac-assets/5.1'
# The asset directory name describes the USD assets, not the simulator runtime.
_VERSIONS = {'isaacsim': '6.0.0.1', 'isaaclab': '0.54.2'}


def runtime_versions():
    profile = os.environ.get('M3_ISAAC_RUNTIME', '6.0')
    if profile != '6.0':
        raise ValueError('M3_ISAAC_RUNTIME must be 6.0; the Isaac 5.1 runtime is no longer used')
    return dict(_VERSIONS)


def configure_asset_root():
    """Prefer the installed local asset tree; explicit overrides must exist."""
    value = os.environ.get('M3_ISAAC_ASSET_ROOT')
    if not value and not DEFAULT_ASSET_ROOT.is_dir():
        return
    root = Path(value or DEFAULT_ASSET_ROOT).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f'M3_ISAAC_ASSET_ROOT is not a directory: {root}')
    import carb.settings

    carb.settings.get_settings().set('/persistent/isaac/asset_root/cloud', str(root))


def enable_legacy_robot_extensions(app):
    """Load the retained 5.x robot APIs explicitly on the newer renderer."""
    if runtime_versions()['isaacsim'] != '6.0.0.1':
        return
    from isaacsim.core.utils.extensions import enable_extension

    for extension in ('isaacsim.robot.manipulators.examples', 'isaacsim.sensors.camera'):
        enable_extension(extension)
    app.update()
