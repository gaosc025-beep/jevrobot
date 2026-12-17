# JevRobot 本地运行

## 安装与预览

在 Linux 上使用 Python 3.11、Git 和可用于 MuJoCo 离屏渲染的 EGL 环境。从项目根目录运行以下命令。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[sim,benchmark]'
.venv/bin/python scripts/setup_libero.py
.venv/bin/jev-robot
```

打开 `http://127.0.0.1:8096/`，选择 LIBERO 任务并点击「预览场景」。预览只启动物理仿真，无需模型密钥。需要 LIBERO-PRO 时，在基础 LIBERO 安装后运行 `.venv/bin/python scripts/setup_libero_pro.py`。

## 模型与正式运行

在「VLM 提供商」中选择 GPT 或 DeepSeek，再选择「VLM 模型」。推理强度和请求上限在「决策参数」中调整。选择随任务保存，续跑沿用原提供商，旧记录默认使用 GPT。Codex 自主工具控制单独选择来源。

DeepSeek 使用 `DEEPSEEK_API_KEY` 或本机 `config/deepseek/apikey.txt`（单行密钥）。[DeepSeek Flash](https://api-docs.deepseek.com/guides/vision/) 支持纯 VLM 直控和 RGB-D 分层。勾选「使用模拟器真值」后还可选纯文本的 V4 Pro。DeepSeek 直接访问官方接口，不使用 GPT 来源或 `CAP_AGENT_BASE_URL`。命令行可指定 `--vlm-provider deepseek --vlm-model deepseek-flash --vlm-reasoning-effort low`。

使用 GPT 时，在运行进程中设置 `OPENAI_API_KEY` 或填写本地的 `config/gpt/openai-apikey.txt`。默认 GPT 模型在 `config/gpt/agents.toml` 中配置，可在 `config/gpt/models.json` 增加可用的图像模型。使用自有中转时，在 `[connection]` 设置 `base_url`，通过 `CAP_AGENT_API_KEY` 提供中转密钥，未安装 codex-switch 时可在网页选择「中转站 API」。只有云端 Jev 需要 `TYPESAFE_API_KEY` 或 `config/jev/apikey.txt`。

### 选择本机小脑

在「Waypoint 分层」下选择「小脑模型」。本机可用的首选项排在前面，浏览器记住上次选择。可直接确认执行，或先点「预加载」。预加载会在本机用合成状态和测试图各请求一次，不会运行仿真或请求 VLM。模型加载或推理失败时不会转发到云端 Jev。纯 VLM 直控和 Codex 自主工具控制不使用小脑。

工作台一次只在显卡上保留一个本地决策服务。运行中的任务使用提交时的模型，切换到另一款或释放显存需要等这些任务结束。同一模型可以复用。续跑沿用原来的模型，在确认前核对提示，尤其是旧的云端任务。运行记录将本地型号和启动用时写入 `jev/execution.json`。任务概览和每个航点的「小脑用时」沿用项目的实测口径，启动加载另列。切换表单不会改写历史费用和用时。

「本次单价」编辑下次运行的型号。历史记录中的单价按钮编辑该条记录的型号。自定义单价保存在浏览器中，同型号一起更新，清空三项可恢复参考价。价格表依据 [DeepSeek 高峰价](https://api-docs.deepseek.com/quick_start/pricing/)、[OpenAI 标准价](https://developers.openai.com/api/docs/pricing) 和 [TypeSafe 单价](https://typesafe.ai/pricing)，按每百万 Token 的美元价格估算。GPT 标准价按单条请求计算缓存读写和长上下文。中转服务实际价格可能不同。选择本地模型时小脑的外部 API 费用为零，所选 VLM 仍按原配置接收数据并可能产生费用。

本地推理需要单独配置 GPU 环境和模型权重。工作台按 [本地模型清单](../src/jev_robot/decision_models.py) 检查 `.artifacts/jev-decision-models/` 中的推理引擎、独立 Python 环境和权重分片。仓库不包含这些文件，缺少资源的模型会显示「未就绪」。启动日志保存在该目录的 `logs/` 下，可选的 `comparison.json` 用于展示本机实测结果。命令行单次任务和未指定 `decision_model` 的分层 API 请求默认使用云端 Jev。

### 执行方式与数据

- 默认 RGB-D 路径使用 SAM3.1 做框选、文本分割和原生视频追踪。安装与验收见下文。
- 真值基线下，VLM 使用任务定义、模拟器几何和执行反馈规划航点。RGB-D 模式下，VLM 注册和规划使用固定相机和可用腕部相机的 RGB、深度预览与标定。规划还会收到可见表面、机器人反馈、近期进展和失败原因。两种模式都保留原有模型和推理强度设置。
- Jev 第一层根据可选子任务、相关测量、验收结果和最近一步反馈选动作。第二层接收超出容差的通道误差，或夹爪目标、当前命令、指位和接触信息。两层动作请求都不发图。RGB-D 模式的独立目标验收和旋转判断按需使用图像。
- 执行前查看页面列出的数据发送内容并确认模型请求预算。运行后可在任务目录的 `jev/NNN-request.json` 查看每次 Jev 请求的 `state` 和 `questions`，在 `jev/trace.jsonl` 查看完整观测与执行记录。
- 在「执行方法」可切换为「纯 VLM 直控」（LIBERO、LIBERO-PRO、RoboLab）。此方法只使用所选视觉模型，直接输出末端位移、旋转和夹爪指令；无需 Jev 密钥或 SAM3.1。任务成功仍由数据集官方评测判定。
- 「Codex 自主工具控制」支持相同数据集。用 `uv pip install --python .venv/bin/python -e '.[codex]'` 安装 MCP 依赖（仿真 worker 也需要此依赖），用 `codex login` 配置 CLI 身份。CLI 不在 PATH 时自动查找 VS Code 自带的 CLI，也可用 `JEV_CODEX_BIN` 指定绝对路径。需要支持 `codex exec --ignore-user-config --ephemeral` 和 HTTP MCP 的 CLI。网页的「Codex 来源」默认沿用 CLI 登录，也可为本次任务选择独立来源。显式选择时使用该来源的模型和凭据，任务记录只保存来源 ID。不会切换桌面登录或加载其他 MCP 服务。
- 服务器从 `~/codex/profiles` 读取本地 TOML（可用 `JEV_CODEX_PROFILES` 指定目录）。来源名称与 codex-switch 一致。选择「Bridge API」后，在「Bridge 密钥组」中选择已配置的组名。选择「ChatGPT 账号」后，可以选择 `default`、`work` 等别名。可用桌面管理器或 `codex-switch chatgpt-add work` 添加账号。项目只保存来源别名。检查通过表示本地配置可读，实际调用还需要有效授权。
- 使用 `codex-switch` 的共享供应商时，网页默认显示「跟随 codex-switch」和当前磁盘配置匹配的账号或组。提交时固定来源 ID，避免 `--ignore-user-config` 忽略桌面中转路由。无法匹配时需重新应用或显式选择来源。命令行可在 `--control-mode codex-tools` 时添加 `--codex-source profile:chatgpt:work`。每次任务独立启动 CLI，不重启桌面后台。
- 选择 Codex 来源时，本机通过 `~/.local/bin/codex-switch`（或 `~/codex/codex-switch`）在线验证。ChatGPT 在启动或续跑前还会复查；授权失效时可打开本机浏览器重新登录同一账号，验证成功后继续。不在网页输入密码或密钥。API 和中转站的 Codex 来源会发送一次简短模型测试，可能产生少量费用。来源验证失败时不会自动改用其他账号。
- 选择 GPT 后，Waypoint 和纯 VLM 使用「GPT API 来源」。来源列表与 codex-switch 共用本机配置，按「ChatGPT 账号」「OpenAI API」「Bridge API」「OpenAI Proxy」的顺序显示。ChatGPT 通过独立的 Codex CLI 处理每次模型请求，附带任务所需的图像和输出格式，不挂载机器人工具。切换账号和启动任务时都会验证登录。其他三项通过 API 发送请求。未安装来源配置时，仍可使用原项目的「中转站 API」和「OpenAI 官方 API」。来源验证通过后才写入项目的 `config/gpt/gpt-source.json`，只记录 ID。运行期间不能更换。
- 命令行示例：`.venv/bin/jev-robot --run-task libero_spatial/0 --control-mode codex-tools --max-tool-calls 30 --consent`。Codex 按需调用 `observe`、`segment`、`read_depth`、`act`。帧 ID 保留最近四次捕获，深度可按像素或本帧最近一次分割的掩码查询。SAM3.1 没有安装时仍可使用其余工具。工具预算包含参数错误的调用，不等于模型请求或费用上限；停止、物理步数和任务时限独立生效。实际调用与结果记录在任务的 `jev/trace.jsonl`，任务成功仍由官方评测判定。
- 命令行可用 `.venv/bin/jev-robot --run-task libero_spatial/0 --consent`。需要真值基线时加 `--use-simulator-truth`。
- RoboLab 使用项目内的 `.venv-isaac6`、`external_tools/source/RoboLab`、`external_tools/source/IsaacLab-2.3.2` 和 `.artifacts/isaac-assets/5.1`。自定义资源目录使用 `JEV_ISAAC_ASSET_ROOT`。参见 [RoboLab 配置](../config/isaac/ROBOLAB.md)。
- RoboDojo 使用独立环境 `.venv-robodojo` 和 `benchmarks/local/datasets/robodojo/Assets` 下的评测资产，支持 Isaac Sim 5.1 和 6。参见 [RoboDojo 配置](../config/isaac/ROBODOJO.md)。
- 页面按回报的 Token 用量估算费用。参考单价由浏览器中的「设置单价」配置。

新运行的报告、图像和录像保存在本地 `.artifacts/runtime/jev-robot/`。`--data-dir` 可指定其他目录。

## Waypoint 运行与记录

VLM 只输出本轮需要选择的计划字段。控制器补齐协议中取值固定的字段，在执行前校验目标、依赖、通道、限值和停止条件。要对照完整输出格式，可在启动进程前设置 `JEV_COMPACT_PLANNER_OUTPUT=0`。这个开关不改变输入。规划原始状态、实际请求和回复分别保存在 `jev/waypoint/gpt/NNNN-source-state.json`、`NNNN-request.json` 和 `NNNN-response.json`。请求中的 `context_metrics` 列出 JSON 字节数、图片数量和像素量。实际 Token 和分段耗时见 `jev/report.json`。

运动过程中每个控制步都读取编码器并执行安全检查。允许读取官方成功布尔值时也逐步检查该值。若视觉条件、事件或推送监测需要连续证据，或适配器没有官方判定，就逐步读取视觉。其余动作根据夹指变化、末端位移和旋转采样，在下一次决策前刷新观测。无法测量的物体保持未知。真值路径只在决策时构建完整场景几何。

RoboLab 同一控制步内的固定和腕部相机共享刷新。Isaac Sim 6 正常运动时，按需在物理步自带的渲染后再渲染两次。场景重置、检查点恢复和旧版仿真仍使用六次刷新。

RoboLab 的 JevRobot Waypoint 默认保留录像、控制日志、评测结果和实际读取的传感器帧。新建运行场景时，默认跳过逐步训练轨迹 `trajectory.hdf5` 和上游状态导出 `robolab/data.hdf5`。需要训练数据时，用 `JEV_RECORD_TRAJECTORY=1` 启动进程。复盘关节运动请看 `jev/trace.jsonl` 的 `waypoint_motor_selected` 和执行反馈，HDF5 的七维动作列不能单独还原关节伺服轨迹。

周期缩略图复用同一步已有的腕部图像，策略读图和强制快照照常采集。需要为每张周期缩略图补采腕部画面时，在仿真 worker 配置中设置 `capture_wrist_keyframes=true`。SAM3.1 跟踪服务和客户端都更新后，跟踪掩码自动使用无损 1 位 PNG。旧版本仍可使用 8 位灰度 PNG。

[RoboLab 抓取避障](waypoint-pickup-clearance.md) 介绍了双视角检查、碰撞反馈和夹取回放。[Waypoint 性能对照](waypoint-performance.md) 记录了实测环境、输入规模和回放限制。

## SAM3.1 安装与验收

SAM3.1 需要 NVIDIA CUDA GPU。安装器把 Meta 源码、独立 Python 环境和约 3.5 GB 的权重放在 `external_tools/SAM3.1/`，不改变仿真环境。Blackwell 显卡使用 `--blackwell` 安装 CUDA 13.0 版本；其他支持 CUDA 12.8 的显卡省略此选项。

```bash
.venv/bin/python scripts/setup_sam31.py --blackwell
.venv/bin/python scripts/setup_sam31.py --check --build-model
.venv/bin/python scripts/check_sam31.py
```

默认经 ModelScope 下载，安装器会核对权重和许可证的官方 SHA-256。也可以用 `--model-source huggingface` 从 `facebook/sam3.1` 下载，需要已获模型访问权限并配置 `HF_TOKEN`。服务在首次调用时自动启动，默认 `http://127.0.0.1:18768`，日志在 `external_tools/SAM3.1/logs/`。可以用 `CAP_SAM31_DEVICE=cuda:1` 选设备，或设置 `CAP_SAM31_URL` 使用兼容的 SAM3.1 服务。已有 `CAP_SAM3_URL` 若指向旧 SAM3 服务，请移除或改为新地址；客户端不会回退到旧模型。

初始 RGB 和已注册掩码建立追踪会话，之后只输入新 RGB 帧。固定相机的掩码来自 SAM3.1，不再用光流传播。深度、标定和机器人自身遮挡过滤仍在项目内处理；无法取得当前有效测量时，目标标为不可见。`scripts/check_sam31.py` 不需要 VLM 或 Jev 密钥或机器人运动，用仓库视频验证框选、文本分割和连续 390 帧追踪。

## 开发与验证

在仓库根目录运行以下命令。要运行完整的 Python 测试，需安装 Codex 工具依赖。前端测试使用 Node.js 18 或更高版本。

```bash
.venv/bin/python -m pip install -e '.[dev,codex]'
.venv/bin/python -m pytest -q
node --test tests/*.cjs
```

工作台的「项目介绍」由两份 README 生成。修改 `README.md` 和 `README.zh-CN.md` 后运行 `.venv/bin/python scripts/build_project_page.py`，连同生成的 `src/jev_robot/static/project.html` 一起提交。

## 第三方声明

共享关节运动代码使用了 EmbodiedJev 的实现，详见 [MIT 声明](../src/jev_robot/licenses/embodied-jev.txt)。界面图标沿用 [Lucide 声明](../src/jev_robot/static/lucide-LICENSE.txt)。依赖由安装步骤单独取得。
