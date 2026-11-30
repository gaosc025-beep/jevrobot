# RoboLab

RoboLab runs in a separate Linux environment with Python 3.12, Isaac Sim `6.0.0.1`, and Isaac Lab `0.54.2` (source tag `v2.3.2`, commit `37ddf626871758333d6ed89cf64ad702aef127d0`). Use the Isaac Sim 6 extension cache and an NVIDIA driver compatible with that installation. From the JevRobot root, apply the bundled compatibility patch to that Isaac Lab checkout before installing it:

```bash
git -C "$ISAACLAB_ROOT" apply --check "$PWD/config/isaac/isaaclab-6.0.patch"
git -C "$ISAACLAB_ROOT" apply "$PWD/config/isaac/isaaclab-6.0.patch"
```

Fetch RoboLab 0.3.1 and its Git LFS scene assets:

```bash
git clone https://github.com/NVlabs/RoboLab.git external_tools/source/RoboLab
git -C external_tools/source/RoboLab checkout --detach ad45d4f974725d020f82c2b0d77d78533aeba2b3
git -C external_tools/source/RoboLab lfs pull
```

Install RoboLab into the Isaac Sim 6 environment without selecting the upstream Isaac Sim 5 extras. Install `httpx`, `pydantic` 2.x and `imageio-ffmpeg` there for the JevRobot worker. The workbench uses `.venv-isaac6/bin/python` and `external_tools/source/RoboLab` by default. Override those paths with `ROBOLAB_PYTHON` and `ROBOLAB_ROOT` when needed. `M3_ISAAC_ASSET_ROOT` can point to a local copy of the NVIDIA USD assets.

Start the workbench from the main Python environment, choose RoboLab, and preview a task before starting a model run.
