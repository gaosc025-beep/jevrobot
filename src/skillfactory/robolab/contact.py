"""Resolve contact paths for the single-world Isaac 6 workbench."""
from __future__ import annotations


def resolve_single_world_contacts(scene):
    from isaaclab.sensors import ContactSensorCfg

    if scene.num_envs != 1:
        raise ValueError('Exact RoboLab contact paths require a single environment')
    for config in vars(scene).values():
        if isinstance(config, ContactSensorCfg):
            # Sim 6 wildcard contact filters also select same-named descendant
            # meshes (plate/plate/plate). Literal paths select only the body.
            config.prim_path = config.prim_path.format(ENV_REGEX_NS='/World/envs/env_0')
            config.filter_prim_paths_expr = [
                path.format(ENV_REGEX_NS='/World/envs/env_0')
                for path in config.filter_prim_paths_expr]
