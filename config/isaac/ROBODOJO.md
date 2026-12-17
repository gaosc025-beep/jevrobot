# RoboDojo evaluation

From the JevRobot root, run the setup with Git LFS on `PATH`:

```bash
.venv/bin/python scripts/setup_robodojo.py
```

This pins the official evaluation source and fetches only `Assets/**` (about 41 GB),
including the simulator assets and official test layouts. It does not fetch the
HDF5 demonstrations or any upstream policy checkpoints. Repeat the command to
resume. `--materialize-only` installs objects that are already in the local cache.

The upstream environment uses Linux, Python 3.11, CUDA, Isaac Sim 5.1 with its
extension cache, and the pinned Isaac Lab and cuRobo v2 forks from the setup
script. The upstream `external_tools/source/RoboDojo/Dockerfile` specifies the
PyTorch and CUDA dependencies. The JevRobot worker also needs `httpx`,
`pydantic>=2`, `imageio-ffmpeg`, `shapely`, and `rtree`.

JevRobot also supports its Isaac Sim 6.0.0.1 and Isaac Lab 0.54.2 environment with
RoboDojo's pinned cuRobo v2 fork installed with the `cu13` extra. Use a dedicated
environment for those dependencies. JevRobot records the simulator version in
each run's `environment.json`. The Isaac Sim 6 path has been exercised with
`stack_bowls`. Score parity across simulator versions remains unverified.

The workbench uses `.venv-robodojo/bin/python` by default. Override it with
`JEV_ROBODOJO_PYTHON`. `JEV_ROBODOJO_SOURCE` and `JEV_ROBODOJO_ASSETS` override the
source and `Assets` directory respectively. Accept the Isaac Sim EULA before launching.

Choose **RoboDojo** in the JevRobot workbench, pick a task, seed (`0`, `1`, or `2`)
and layout, then preview or run it as with RoboLab. The instruction is supplied by
the selected native layout. Preview requires no model keys. Runs use calibrated
RGB-D and encoder observations for the policy and native RoboDojo task scoring.
With two ARX-X5 arms, the planner receives both tools' measured states and a
short bimanual skill. Each waypoint names its active arm. The other arm holds
its current pose and jaw command, so staged support and handoffs use waypoints
on alternating arms. `push_T` and `push_T_random` also provide an initial arm
suggestion from RGB-D and IK probes when the block and pad are registered.
