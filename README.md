<h1 align="center">Reason Where It Matters: Heterogeneous Reasoning for Efficient Robotic Manipulation</h1>

<!-- inline-zh -->
<details>
<summary><strong>简体中文</strong></summary>

![论文框架总图。以转动炉灶旋钮为例，展示物体感知、关键位姿规划、Jev 闭环执行和技能积累。](src/jev_robot/static/project-media/framework.jpg)

<p align="center"><img src="src/jev_robot/static/project-media/sparse-poses-zh.svg" width="520" alt="VLM 只需生成稀疏位姿，机器人即可完成任务。"></p>

JevRobot 的 VLM 直接输出**稀疏过程点和目标位姿**。**Jev** 根据反馈决定并执行每一步动作。

**无需针对任务训练，LIBERO-PRO 总成功率达 92%。** 在 LIBERO-Long 上，同一模型直接控制时成功率为 38%，配合 Jev 达到 100%，平均推理费用从 1.87 美元降至 0.65 美元。

## 看机器人完成任务

左列是完整成功录像的 2 倍速循环，右侧是同一次运行中一个关键步骤的执行前后。执行前图中，橙点标出途经位姿，绿点标出目标位姿。三项任务均通过 LIBERO 官方判定。

| 成功录像 | 稀疏位姿航点 | 航点执行 |
| :--- | :--- | :--- |
| <img src="src/jev_robot/static/project-media/drawer.gif" width="390" alt="收碗并关上抽屉的完整操作"><br> **收碗关抽屉** · LIBERO-PRO Long<br> `libero_pro_10_swap/3` | <img src="src/jev_robot/static/project-media/drawer-before.jpg" width="220" alt="WP 0002 执行前，夹爪持碗对准抽屉开口"><br> `wp_0002` · 从开口移入 | <img src="src/jev_robot/static/project-media/drawer-after.jpg" width="220" alt="WP 0002 执行后，碗已放入抽屉"><br> 松爪，把碗留在抽屉里 |
| <img src="src/jev_robot/static/project-media/stove.gif" width="390" alt="夹住并转动炉灶旋钮的完整操作"><br> **转动炉灶旋钮** · LIBERO-PRO Goal<br> `libero_pro_goal_swap/7` | <img src="src/jev_robot/static/project-media/stove-before.jpg" width="220" alt="WP 0001 执行前，夹爪接近旋钮"><br> `wp_0001` · 对准凸起的旋钮 | <img src="src/jev_robot/static/project-media/stove-after.jpg" width="220" alt="WP 0001 执行后，炉灶点亮"><br> 转动旋钮，炉面点亮 |
| <img src="src/jev_robot/static/project-media/book.gif" width="390" alt="抓书并插入收纳架后槽的完整操作"><br> **把书插入后槽** · LIBERO-Long<br> `libero_10/5` | <img src="src/jev_robot/static/project-media/book-before.jpg" width="220" alt="WP 0006 执行前，书对准后槽"><br> `wp_0006` · 对准后槽 | <img src="src/jev_robot/static/project-media/book-after.jpg" width="220" alt="WP 0006 执行后，书已插入后槽"><br> 保持书身直立，向下插入 |

## 为什么分层

![图 1：机器人操作中的决策方式。](src/jev_robot/static/project-media/fig1.png)

| 路线 | 任务变化时的难点 |
| :--- | :--- |
| CaP（生成控制程序） | 生成的程序要预先写好反馈分支。遇到没写进程序的偏差，往往需要重新生成代码。 |
| WAM（世界动作模型） | 依赖学到的物理变化规律。物体换位或接触方式改变，预测与实际运动可能偏离。 |
| VLA（视觉语言动作模型） | 从演示学习图像到动作的映射。熟悉的物体换了位置，或指令改指另一件物体，原有动作就可能失准。 |
| VLM 直接控制 | 能理解新指令，但每次局部调整都调用大模型，等待时间和推理费用随之累积。 |

JevRobot 把大模型用在选目标和重规划上，把每一步纠偏交给 Jev。执行中验证过的经验还能跨任务复用。例如，把碗放入抽屉和把书插入后槽，都要先越过边缘、对准开口，再下放。

## 实验结果

**指令改指与位置交换条件下的 LIBERO-PRO 成功率（%），在各任务集内取平均。**

| 路线 | 方法 | Spatial | Object | Goal | Long | 总体 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| VLA | OpenVLA | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| VLA | GR00T N1.7 | 26.0 | 5.0 | 6.0 | 5.0 | 10.5 |
| VLA | π₀.₅ | 11.0 | 9.0 | 19.0 | 5.0 | 10.8 |
| VLA | RageVLA | 58.0 | 96.0 | 28.0 | 41.0 | 55.5 |
| WAM | Fast-WAM | 34.0 | 7.0 | 11.0 | 10.0 | 15.4 |
| WAM | LaWAM | 41.0 | 10.0 | 19.0 | 12.0 | 20.5 |
| WAM | VPP2 | 56.0 | 53.0 | 46.0 | 26.0 | 45.0 |
| 智能体 | CaP-X | 13.0 | 20.0 | 22.0 | 未报告 | 18.2 |
| 智能体 | ASPIRE | 67.0 | 72.0 | 55.0 | 40.0 | 58.5 |
| 智能体 | RPent | 90.0 | 100.0 | 80.0 | 75.0 | 86.3 |
| **Waypoint 分层** | **JevRobot** | **100.0** | **100.0** | **80.0** | **88.0** | **92.0** |

**在 LIBERO-Long 上的任务表现与推理效率。**

| 方法 | 推理强度 | 成功率（%） | 耗时（分钟） | 推理费用（美元） |
| :--- | :--- | ---: | ---: | ---: |
| GPT-6.2 Sol | Medium | 38.00 | 8.80 | 1.87 |
| Gemini-4 Argon | High | 46.00 | 32.10 | 7.61 |
| GPT-6 Astra | High | 52.00 | 8.70 | 7.36 |
| Claude Fable 5.2 | High | 61.00 | 26.30 | 7.95 |
| **GPT-6.2 Sol + Jev** | **Medium** | **100.0** | **4.09** | **0.65** |

**技能智能体（π<sub>E</sub>）在 LIBERO-Long 上的消融实验。**

| 配置 | 技能积累模块 | 成功率（%） | 增益（百分点） |
| :--- | :--- | ---: | ---: |
| 基础模型 | 关闭 | 80.0 | 基准 |
| **完整模型** | **开启** | **100.0** | **+20.0** |

</details>
<!-- /inline-zh -->

![Framework overview. A stove-knob task illustrates object perception, waypoint planning, closed-loop control with Jev, and skill accumulation.](src/jev_robot/static/project-media/framework.jpg)

<p align="center"><img src="src/jev_robot/static/project-media/sparse-poses.svg" width="520" alt="The robot can complete the task with only sparse poses from the VLM."></p>

In JevRobot, the VLM directly outputs **sparse intermediate waypoints and a target pose**. **Jev** selects and executes individual robot actions in a closed loop.

**JevRobot achieves 92% success on LIBERO-PRO without task-specific training.** On LIBERO-Long, pairing the same planner with Jev raises success from 38% to 100% and cuts average inference cost from USD 1.87 to USD 0.65 per task.

## The robot in action

Each loop shows a complete run at 2× speed. The two frames beside it show one waypoint from that run, before and after execution. In the before frame, orange marks intermediate targets and green marks the final target. All three runs passed LIBERO’s official evaluation.

| Successful run | Sparse pose waypoints | Waypoint execution |
| :--- | :--- | :--- |
| <img src="src/jev_robot/static/project-media/drawer.gif" width="390" alt="The robot puts a bowl away and closes the drawer"><br> **Put the bowl away** · LIBERO-PRO Long<br> `libero_pro_10_swap/3` | <img src="src/jev_robot/static/project-media/drawer-before.jpg" width="220" alt="The gripper holds the bowl over the drawer opening"><br> `wp_0002` · Carry the bowl over the opening | <img src="src/jev_robot/static/project-media/drawer-after.jpg" width="220" alt="The bowl rests inside the drawer"><br> Release the bowl onto the drawer floor |
| <img src="src/jev_robot/static/project-media/stove.gif" width="390" alt="The robot turns on the stove"><br> **Turn on the stove** · LIBERO-PRO Goal<br> `libero_pro_goal_swap/7` | <img src="src/jev_robot/static/project-media/stove-before.jpg" width="220" alt="The gripper approaches the raised grip on the knob"><br> `wp_0001` · Align the jaws with the knob | <img src="src/jev_robot/static/project-media/stove-after.jpg" width="220" alt="The burner lights after the knob turns"><br> Turn the knob until the burner lights |
| <img src="src/jev_robot/static/project-media/book.gif" width="390" alt="The robot inserts a book into the rear slot of a caddy"><br> **Shelve the book** · LIBERO-Long<br> `libero_10/5` | <img src="src/jev_robot/static/project-media/book-before.jpg" width="220" alt="The gripper holds the book above the rear slot"><br> `wp_0006` · Center the book over the rear slot | <img src="src/jev_robot/static/project-media/book-after.jpg" width="220" alt="The upright book has entered the slot"><br> Lower the book upright into the slot |

## Why split planning from control?

![Fig. 1. Decision-making approaches for robotic manipulation.](src/jev_robot/static/project-media/fig1.png)

| Approach | What happens when the task changes? |
| :--- | :--- |
| Code as Policies (CaP) | A program can recover from the conditions its feedback branches cover. An unexpected slip can require new code. |
| World action models (WAM) | A model predicts how the scene will change. A new object layout or contact can make the actual motion diverge from its prediction. |
| Vision-language-action policies (VLA) | A policy learns actions from demonstrations. Moving a familiar object or changing which object the instruction refers to can make a learned action miss its target. |
| Direct vision-language control | The model can interpret a new instruction, but querying it for each small correction adds time and inference cost. |

JevRobot calls the large model to set or revise a goal. Jev makes the corrections between waypoints. A skill verified in one task can guide another. Placing a bowl in a drawer and inserting a book into a caddy both require clearing the rim and aligning with the opening before lowering the object.

## Results

**LIBERO-PRO success (%) under instruction redirection and position swapping, averaged within each suite.**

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
| **Waypoint hierarchy** | **JevRobot** | **100.0** | **100.0** | **80.0** | **88.0** | **92.0** |

**Performance and inference efficiency on LIBERO-Long.**

| Method | Reasoning effort | Success (%) | Time (min) | Inference cost (USD) |
| :--- | :--- | ---: | ---: | ---: |
| GPT-6.2 Sol | Medium | 38.00 | 8.80 | 1.87 |
| Gemini-4 Argon | High | 46.00 | 32.10 | 7.61 |
| GPT-6 Astra | High | 52.00 | 8.70 | 7.36 |
| Claude Fable 5.2 | High | 61.00 | 26.30 | 7.95 |
| **GPT-6.2 Sol + Jev** | **Medium** | **100.0** | **4.09** | **0.65** |

**Ablation of the Skill Agent (π<sub>E</sub>) on LIBERO-Long.**

| Configuration | Skill Agent | Success (%) | Gain (percentage points) |
| :--- | :--- | ---: | ---: |
| Base model | Off | 80.0 | Baseline |
| **Full model** | **On** | **100.0** | **+20.0** |
