"""Launch Isaac Lab before importing any simulator-backed RoboLab modules."""
from __future__ import annotations


def launch_app(headless):
    from importlib.metadata import version

    from skillfactory.robolab.catalog import ROBO_LAB_VERSION
    from skillfactory.runtime_profile import runtime_versions
    for package, expected in [('isaaclab', runtime_versions()['isaaclab']), ('robolab', ROBO_LAB_VERSION)]:
        actual = version(package)
        if actual != expected:
            raise RuntimeError(f'Expected {package} {expected}; installed {actual}')
    from isaaclab.app import AppLauncher
    options = {}
    if runtime_versions()['isaacsim'] == '6.0.0.1':
        import isaacsim
        from pathlib import Path
        options['kit_args'] = '--/app/useFabricSceneDelegate=false'
        options['experience'] = str(Path(isaacsim.__file__).parent /
                                    'apps/isaacsim.exp.base.python.kit')
    device = 'cpu' if runtime_versions()['isaacsim'] == '6.0.0.1' else 'cuda:0'
    launcher = AppLauncher(headless=headless, enable_cameras=True, device=device, **options)
    if runtime_versions()['isaacsim'] == '6.0.0.1':
        import carb.settings
        carb.settings.get_settings().set_bool('/isaaclab/cameras_enabled', True)
    from skillfactory.runtime_profile import configure_asset_root
    configure_asset_root()
    # Isaac Lab's minimal app does not enable the optional Lula extension.
    from isaacsim.core.utils.extensions import enable_extension
    enable_extension('isaacsim.robot_motion.motion_generation')
    launcher.app.update()
    return launcher.app


def run_worker(*args):
    from skillfactory.robolab.runtime import worker_main
    return worker_main(*args)


if __name__ == '__main__':
    from skillfactory.worker import main
    main(launch_app=launch_app, run_worker=run_worker)
