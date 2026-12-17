<h1 align="center">Reason Where It Matters: Heterogeneous Reasoning for Efficient Robotic Manipulation</h1>

<p align="center"><strong>English</strong> · <a href="README.zh-CN.md" lang="zh-CN"><kbd>简体中文</kbd></a></p>

<p align="center"><a href="#updates">Updates</a> · <a href="#the-robot-in-action">Demos</a> · <a href="#results">Results</a> · <a href="#quick-start">Quick start</a></p>

![Framework overview. A stove-knob task illustrates object perception, waypoint planning, closed-loop control with Jev, and skill accumulation.](src/jev_robot/static/project-media/framework.jpg)

<p align="center"><img src="src/jev_robot/static/project-media/sparse-poses.svg" width="520" alt="The robot can complete the task with only sparse poses from the VLM."></p>

<table align="center" width="85%">
  <tr><th width="33%">WP6 · Before</th><th width="33%">WP6 · After</th><th width="34%">WP6 action segment</th></tr>
  <tr>
    <td align="center" width="33%"><img src="src/jev_robot/static/project-media/microwave-wp6-before.png" width="100%" alt="WP6 before execution with microwave door, body, yellow mug, and waypoints segmented"></td>
    <td align="center" width="33%"><img src="src/jev_robot/static/project-media/microwave-wp6-after.png" width="100%" alt="WP6 after execution with microwave door, body, yellow mug, and waypoints segmented"></td>
    <td align="center" width="34%"><img src="src/jev_robot/static/project-media/microwave-wp6.gif" width="100%" alt="WP6 motion segment from the full trajectory video"></td>
  </tr>
</table>

In JevRobot, the VLM directly outputs **sparse intermediate waypoints and a target pose**. **Jev** selects and executes individual robot actions in a closed loop.

**JevRobot achieves 92% success on LIBERO-PRO without task-specific training.** On LIBERO-Long, pairing the same planner with Jev raises success from 38% to 100% and cuts average inference cost from $1.87 to $0.65 per task.

## Updates

- **2026-12-17** · Choose [GPT or DeepSeek](docs/local-setup.md#模型与正式运行) per run.
- **2026-12-16** · The [self-improving agent](docs/waypoint-experience.md) reviews past runs and tests new strategies on held-out tasks.
- **2026-12-15** · Open-source [D3 Ultra](https://huggingface.co/vllm-sr/d3-ultra-NVFP4) can now replace cloud Jev for local action selection.
- **2026-12-08** · Added [direct VLM control and Codex tools](docs/local-setup.md#执行方式与数据).
- **2026-12-02** · Added [RoboDojo](config/isaac/ROBODOJO.md) bimanual evaluation across 54 task variants.
- **2026-11-30** · Added 120 [RoboLab](config/isaac/ROBOLAB.md) manipulation tasks.

## The robot in action

Each loop shows a complete run at 2× speed. The two frames beside it show one waypoint from that run, before and after execution. In the before frame, orange marks intermediate targets and green marks the final target. All three runs passed LIBERO’s official evaluation.

<table class="robot-runs" width="100%">
  <tr><th width="46%">Demo</th><th width="27%">Sparse pose waypoints</th><th width="27%">Waypoint execution</th></tr>
  <tr>
    <td><img src="src/jev_robot/static/project-media/drawer.gif" width="100%" alt="The robot puts a bowl away and closes the drawer"><br> <strong>Put the bowl away</strong> · LIBERO-PRO Long<br> <code>libero_pro_10_swap/3</code></td>
    <td><img src="src/jev_robot/static/project-media/drawer-before.jpg" width="100%" alt="The gripper holds the bowl over the drawer opening"><br> <code>wp_0002</code> · Carry the bowl over the opening</td>
    <td><img src="src/jev_robot/static/project-media/drawer-after.jpg" width="100%" alt="The bowl rests inside the drawer"><br> Release the bowl onto the drawer floor</td>
  </tr>
  <tr>
    <td><img src="src/jev_robot/static/project-media/stove.gif" width="100%" alt="The robot turns on the stove"><br> <strong>Turn on the stove</strong> · LIBERO-PRO Goal<br> <code>libero_pro_goal_swap/7</code></td>
    <td><img src="src/jev_robot/static/project-media/stove-before.jpg" width="100%" alt="The gripper approaches the raised grip on the knob"><br> <code>wp_0001</code> · Align the jaws with the knob</td>
    <td><img src="src/jev_robot/static/project-media/stove-after.jpg" width="100%" alt="The burner lights after the knob turns"><br> Turn the knob until the burner lights</td>
  </tr>
  <tr>
    <td><img src="src/jev_robot/static/project-media/book.gif" width="100%" alt="The robot inserts a book into the rear slot of a caddy"><br> <strong>Shelve the book</strong> · LIBERO-Long<br> <code>libero_10/5</code></td>
    <td><img src="src/jev_robot/static/project-media/book-before.jpg" width="100%" alt="The gripper holds the book above the rear slot"><br> <code>wp_0006</code> · Center the book over the rear slot</td>
    <td><img src="src/jev_robot/static/project-media/book-after.jpg" width="100%" alt="The upright book has entered the slot"><br> Lower the book upright into the slot</td>
  </tr>
</table>

## Why split planning from control?

![Fig. 1. Decision-making approaches for robotic manipulation.](src/jev_robot/static/project-media/fig1.png)

| Approach | What happens when the task changes? |
| :--- | :--- |
| Code as Policies (CaP) | A program can recover from the conditions its feedback branches cover. An unexpected slip can require new code. |
| World action models (WAM) | A model predicts how the scene will change. A new object layout or contact can make the actual motion diverge from its prediction. |
| Vision-language-action policies (VLA) | A policy learns actions from demonstrations. Moving a familiar object or changing which object the instruction refers to can make a learned action miss its target. |
| Direct vision-language control | The model can interpret a new instruction, but querying it for each small correction adds time and inference cost. |

JevRobot calls the large model to set or revise a goal. Jev makes the corrections between waypoints. A skill verified in one task can guide another. Placing a bowl in a drawer and inserting a book into a caddy both require clearing the rim and aligning with the opening before lowering the object.

The [self-improving agent](docs/waypoint-experience.md) reviews waypoint feedback. If the wrist reaches its limit while [turning a mug upright](docs/waypoint-pickup-clearance.md), the agent can suggest setting the mug on its side and grasping it again by the rim.

## Results

**LIBERO-PRO success (%) under P1 and P2, averaged within each suite.**

| Approach | Method | Spatial | Object | Goal | Long | Overall |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| VLA | OpenVLA | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| VLA | GR00T N1.7 | 26.0 | 5.0 | 6.0 | 5.0 | 10.5 |
| VLA | π₀.₅ | 11.0 | 9.0 | 19.0 | 5.0 | 10.8 |
| VLA | RageVLA | 58.0 | 96.0 | 28.0 | 41.0 | 55.5 |
| WAM | Fast-WAM | 34.0 | 7.0 | 11.0 | 10.0 | 15.4 |
| WAM | LaWAM | 41.0 | 10.0 | 19.0 | 12.0 | 20.5 |
| WAM | VPP2 | 56.0 | 53.0 | 46.0 | 26.0 | 45.0 |
| Agent | CaP-X | 13.0 | 20.0 | 22.0 | - | 18.2 |
| Agent | ASPIRE | 67.0 | 72.0 | 55.0 | 40.0 | 58.5 |
| Agent | RPent | 90.0 | 100.0 | 80.0 | 75.0 | 86.3 |
| **Agent** | **JevRobot** | **100.0** | **100.0** | **80.0** | **88.0** | **92.0** |

**Success rate, runtime, and inference cost on LIBERO-Long for Ours versus VLMs that output robot actions directly.**

| Method | Reasoning effort | Success (%) | Time (min) | Inference cost (USD) |
| :--- | :--- | ---: | ---: | ---: |
| GPT-6.2 Sol | Medium | 38.00 | 8.80 | 1.87 |
| Gemini-4 Argon | High | 46.00 | 32.10 | 7.61 |
| GPT-6 Astra | High | 52.00 | 8.70 | 7.36 |
| Claude Fable 5.2 | High | 61.00 | 26.30 | 7.95 |
| **Ours** | **Medium** | **100.0** | **4.09** | **0.65** |

**Ablation of the Skill Agent (π<sub>E</sub>) on LIBERO-Long.**

| Configuration | Skill Agent | Success (%) | Gain (percentage points) |
| :--- | :--- | ---: | ---: |
| Base model | Off | 80.0 | Baseline |
| **Full model** | **On** | **100.0** | **+20.0** |

## Quick start

On Linux with Python 3.11 and Git, run these commands from the repository root. LIBERO scene previews require EGL for offscreen rendering.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[sim,benchmark]'
.venv/bin/python scripts/setup_libero.py
.venv/bin/jev-robot
```

Open [the workbench](http://127.0.0.1:8096/), select a LIBERO task and click **预览场景** to preview the scene without API keys. For a model run, choose your VLM and review the [model and SAM3.1 setup](docs/local-setup.md) (Chinese). [RoboLab](config/isaac/ROBOLAB.md) and [RoboDojo](config/isaac/ROBODOJO.md) use separate Isaac Sim environments.
