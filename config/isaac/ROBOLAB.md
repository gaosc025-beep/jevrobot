# RoboLab

RoboLab uses a dedicated Linux environment at `.venv-isaac6` with Python 3.12, Isaac Sim `6.0.0.1`, and Isaac Lab `0.54.2` (source tag `v2.3.2`). Use the Isaac Sim 6 extension cache and an NVIDIA driver compatible with that installation. For a fresh checkout, run these commands from the JevRobot root to prepare the local Isaac Lab source and apply the bundled compatibility patch.

```bash
ISAACLAB_ROOT="$PWD/external_tools/source/IsaacLab-2.3.2"
git clone https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_ROOT"
git -C "$ISAACLAB_ROOT" checkout --detach 37ddf626871758333d6ed89cf64ad702aef127d0
git -C "$ISAACLAB_ROOT" apply --check "$PWD/config/isaac/isaaclab-6.0.patch"
git -C "$ISAACLAB_ROOT" apply "$PWD/config/isaac/isaaclab-6.0.patch"
```

Fetch RoboLab 0.3.1 and its Git LFS scene assets:

```bash
git clone https://github.com/NVlabs/RoboLab.git external_tools/source/RoboLab
git -C external_tools/source/RoboLab checkout --detach ad45d4f974725d020f82c2b0d77d78533aeba2b3
git -C external_tools/source/RoboLab lfs pull
```

Install the patched Isaac Lab packages and RoboLab into the Isaac Sim 6 environment from these local checkouts. Use RoboLab's base dependencies and install `httpx`, `pydantic` 2.x and `imageio-ffmpeg` for the JevRobot worker. Keep local NVIDIA USD assets under `.artifacts/isaac-assets/5.1/Isaac`. The directory label refers to the USD release. Optional path overrides are `ROBOLAB_PYTHON`, `ROBOLAB_ROOT` and `JEV_ISAAC_ASSET_ROOT`.

After moving the project, rebuild the virtual environment and its editable installs at the new path. Verify the resolved source paths with the following commands.

```bash
.venv/bin/python -c 'from skillfactory.robolab.catalog import validate_source, resolve_python; print(validate_source(), resolve_python())'
.venv-isaac6/bin/python -I -c 'from importlib.util import find_spec; print(*(find_spec(name).origin for name in ("isaaclab", "robolab", "isaacsim")), sep="\n")'
```

Start the workbench from the main Python environment, choose RoboLab, and preview a task before starting a model run.

The suite selector follows the [official difficulty labels](https://github.com/NVlabs/RoboLab/blob/ad45d4f974725d020f82c2b0d77d78533aeba2b3/docs/benchmark.md): Simple (64 tasks), Moderate (39), and Complex (17). The bundled catalog reads each label and score from the pinned release's `robolab/tasks/_metadata/task_metadata.json`.

Waypoint and direct VLM runs have a wall-clock budget of 15 minutes for Simple, 25 for Moderate, and 45 for Complex tasks. The worker watchdog allows an additional two minutes for startup and shutdown. Local runs disable the official simulation timeout while retaining task success and failure conditions. Evaluation records keep the original `episode_length_s` for reference and set `episode_time_limit_enabled` to false.
