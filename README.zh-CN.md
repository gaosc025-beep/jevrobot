<h1 align="center">Reason Where It Matters: Heterogeneous Reasoning for Efficient Robotic Manipulation</h1>

<p align="center"><a href="README.md" lang="en"><kbd>English</kbd></a> · <strong>简体中文</strong></p>

<p align="center"><a href="#更新日志">更新日志</a> · <a href="#看机器人完成任务">任务演示</a> · <a href="#实验结果">实验结果</a> · <a href="#快速开始">快速开始</a></p>

![论文框架总图。以转动炉灶旋钮为例，展示物体感知、关键位姿规划、Jev 闭环执行和技能积累。](src/jev_robot/static/project-media/framework.jpg)

<p align="center"><img src="src/jev_robot/static/project-media/sparse-poses-zh.svg" width="520" alt="VLM 只需生成稀疏位姿，机器人即可完成任务。"></p>

<table align="center" width="85%">
  <tr><th width="33%">WP6 · 执行前</th><th width="33%">WP6 · 执行后</th><th width="34%">WP6 动作片段</th></tr>
  <tr>
    <td align="center" width="33%"><img src="src/jev_robot/static/project-media/microwave-wp6-before.png" width="100%" alt="WP6 执行前，微波炉门、机身、黄色马克杯及航点分割标注"></td>
    <td align="center" width="33%"><img src="src/jev_robot/static/project-media/microwave-wp6-after.png" width="100%" alt="WP6 执行后，微波炉门、机身、黄色马克杯及航点分割标注"></td>
    <td align="center" width="34%"><img src="src/jev_robot/static/project-media/microwave-wp6.gif" width="100%" alt="从完整轨迹视频截取的 WP6 动作片段"></td>
  </tr>
</table>

JevRobot 的 VLM 直接输出**稀疏过程点和目标位姿**。**Jev** 根据反馈决定并执行每一步动作。

**无需针对任务训练，LIBERO-PRO 总成功率达 92%。** 在 LIBERO-Long 上，同一模型直接控制时成功率为 38%，配合 Jev 达到 100%，平均推理费用从 1.87 美元降至 0.65 美元。

## 更新日志

- **2026-12-17** · 支持按任务切换 [GPT 与 DeepSeek](docs/local-setup.md#模型与正式运行)。
- **2026-12-16** · [自进化 Agent](docs/waypoint-experience.md) 自动总结成败经验，跨任务验证新策略。
- **2026-12-15** · 支持用开源模型 [D3 Ultra](https://huggingface.co/vllm-sr/d3-ultra-NVFP4) 替代云端 Jev，在本地决策。
- **2026-12-08** · 新增[纯 VLM 直控和 Codex 工具控制](docs/local-setup.md#执行方式与数据)。
- **2026-12-02** · 接入 [RoboDojo](config/isaac/ROBODOJO.md) 双臂评测，覆盖 54 个任务变体。
- **2026-11-30** · 接入 [RoboLab](config/isaac/ROBOLAB.md) 的 120 项操作任务。

## 看机器人完成任务

左列是完整成功录像的 2 倍速循环，右侧是同一次运行中一个关键步骤的执行前后。执行前图中，橙点标出途经位姿，绿点标出目标位姿。三项任务均通过 LIBERO 官方判定。

<table class="robot-runs" width="100%">
  <tr><th width="46%">成功录像</th><th width="27%">稀疏位姿航点</th><th width="27%">航点执行</th></tr>
  <tr>
    <td><img src="src/jev_robot/static/project-media/drawer.gif" width="100%" alt="收碗并关上抽屉的完整操作"><br> <strong>收碗关抽屉</strong> · LIBERO-PRO Long<br> <code>libero_pro_10_swap/3</code></td>
    <td><img src="src/jev_robot/static/project-media/drawer-before.jpg" width="100%" alt="WP 0002 执行前，夹爪持碗对准抽屉开口"><br> <code>wp_0002</code> · 从开口移入</td>
    <td><img src="src/jev_robot/static/project-media/drawer-after.jpg" width="100%" alt="WP 0002 执行后，碗已放入抽屉"><br> 松爪，把碗留在抽屉里</td>
  </tr>
  <tr>
    <td><img src="src/jev_robot/static/project-media/stove.gif" width="100%" alt="夹住并转动炉灶旋钮的完整操作"><br> <strong>转动炉灶旋钮</strong> · LIBERO-PRO Goal<br> <code>libero_pro_goal_swap/7</code></td>
    <td><img src="src/jev_robot/static/project-media/stove-before.jpg" width="100%" alt="WP 0001 执行前，夹爪接近旋钮"><br> <code>wp_0001</code> · 对准凸起的旋钮</td>
    <td><img src="src/jev_robot/static/project-media/stove-after.jpg" width="100%" alt="WP 0001 执行后，炉灶点亮"><br> 转动旋钮，炉面点亮</td>
  </tr>
  <tr>
    <td><img src="src/jev_robot/static/project-media/book.gif" width="100%" alt="抓书并插入收纳架后槽的完整操作"><br> <strong>把书插入后槽</strong> · LIBERO-Long<br> <code>libero_10/5</code></td>
    <td><img src="src/jev_robot/static/project-media/book-before.jpg" width="100%" alt="WP 0006 执行前，书对准后槽"><br> <code>wp_0006</code> · 对准后槽</td>
    <td><img src="src/jev_robot/static/project-media/book-after.jpg" width="100%" alt="WP 0006 执行后，书已插入后槽"><br> 保持书身直立，向下插入</td>
  </tr>
</table>

## 为什么分层

![图 1：机器人操作中的决策方式。](src/jev_robot/static/project-media/fig1.png)

| 路线 | 任务变化时的难点 |
| :--- | :--- |
| CaP（生成控制程序） | 生成的程序要预先写好反馈分支。遇到没写进程序的偏差，往往需要重新生成代码。 |
| WAM（世界动作模型） | 依赖学到的物理变化规律。物体换位或接触方式改变，预测与实际运动可能偏离。 |
| VLA（视觉语言动作模型） | 从演示学习图像到动作的映射。熟悉的物体换了位置，或指令改指另一件物体，原有动作就可能失准。 |
| VLM 直接控制 | 能理解新指令，但每次局部调整都调用大模型，等待时间和推理费用随之累积。 |

JevRobot 把大模型用在选目标和重规划上，把每一步纠偏交给 Jev。执行中验证过的经验还能跨任务复用。例如，把碗放入抽屉和把书插入后槽，都要先越过边缘、对准开口，再下放。

[自进化 Agent](docs/waypoint-experience.md) 会复盘航点反馈。例如，[扶正倒扣的杯子](docs/waypoint-pickup-clearance.md)时，如果手腕转到关节限位，它可以建议先把杯子侧放，再换抓杯口。

## 实验结果

**P1 和 P2 条件下的 LIBERO-PRO 成功率（%），在各任务集内取平均。**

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

**在 LIBERO-Long 上比较 Ours 与直接输出机器人动作的 VLM 基线的成功率、耗时和推理费用。**

| 方法 | 推理强度 | 成功率（%） | 耗时（分钟） | 推理费用（美元） |
| :--- | :--- | ---: | ---: | ---: |
| GPT-6.2 Sol | Medium | 38.00 | 8.80 | 1.87 |
| Gemini-4 Argon | High | 46.00 | 32.10 | 7.61 |
| GPT-6 Astra | High | 52.00 | 8.70 | 7.36 |
| Claude Fable 5.2 | High | 61.00 | 26.30 | 7.95 |
| **Ours** | **Medium** | **100.0** | **4.09** | **0.65** |

**技能智能体（π<sub>E</sub>）在 LIBERO-Long 上的消融实验。**

| 配置 | 技能积累模块 | 成功率（%） | 增益（百分点） |
| :--- | :--- | ---: | ---: |
| 基础模型 | 关闭 | 80.0 | 基准 |
| **完整模型** | **开启** | **100.0** | **+20.0** |

## 快速开始

在装有 Python 3.11 和 Git 的 Linux 上，从仓库根目录运行以下命令。预览 LIBERO 场景需要支持 EGL 离屏渲染。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[sim,benchmark]'
.venv/bin/python scripts/setup_libero.py
.venv/bin/jev-robot
```

打开[工作台](http://127.0.0.1:8096/)，选择一个 LIBERO 任务，点击**预览场景**即可查看仿真环境，无需 API 密钥。正式运行前，请选择 VLM 并按[本地运行指南](docs/local-setup.md)配置模型和 SAM3.1。[RoboLab](config/isaac/ROBOLAB.md) 和 [RoboDojo](config/isaac/ROBODOJO.md) 各自使用独立的 Isaac Sim 环境。
