# JevRobot 本地运行

## 安装与预览

在 Linux 上使用 Python 3.11、Git 和可用于 MuJoCo 离屏渲染的 EGL 环境。从项目根目录运行以下命令。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[sim,benchmark]'
.venv/bin/python scripts/setup_libero.py
.venv/bin/jev-robot
```

打开 `http://127.0.0.1:8091/`，选择 LIBERO 任务并点击「预览场景」。预览只启动物理仿真，无需模型密钥。需要 LIBERO-PRO 时，在基础 LIBERO 安装后运行 `.venv/bin/python scripts/setup_libero_pro.py`。

## 模型与正式运行

通过运行进程的环境设置 `OPENAI_API_KEY` 和 `TYPESAFE_API_KEY`，或分别在本地 `config/gpt/openai-apikey.txt` 和 `config/jev/apikey.txt` 中填写。默认 GPT 模型在 `config/gpt/agents.toml` 中配置，可在 `config/gpt/models.json` 增加可用的图像模型。使用自有中转时，在 `[connection]` 设置 `base_url`，通过 `CAP_AGENT_API_KEY` 提供中转密钥，并在网页选择「中转站 API」。

- 默认 RGB-D 路径需要 SAM3。运行 `.venv/bin/python scripts/setup_sam3.py` 安装本地服务，或用 `CAP_SAM3_URL` 指定已部署的兼容服务。安装器的 `--help` 列出 CPU、Blackwell 和权重下载选项。
- 真值基线从仿真器读取数据集实体及几何。默认 RGB-D 路径从相机图像与深度测量实体。执行前查看页面列出的数据发送内容并确认模型请求预算。
- 命令行可用 `.venv/bin/jev-robot --run-task libero_spatial/0 --consent`。需要真值基线时加 `--use-simulator-truth`。
- RoboLab 需要单独准备 Isaac Sim 6 环境。参见 [RoboLab 配置](../config/isaac/ROBOLAB.md)。
- 页面按回报的 Token 用量估算费用。参考单价由浏览器中的「设置单价」配置。

新运行的报告、图像和录像保存在本地 `.artifacts/runtime/jev-robot/`。`--data-dir` 可指定其他目录。

## 第三方声明

共享关节运动代码使用了 EmbodiedJev 的实现，详见 [MIT 声明](../src/jev_robot/licenses/embodied-jev.txt)。界面图标沿用 [Lucide 声明](../src/jev_robot/static/lucide-LICENSE.txt)。依赖由安装步骤单独取得。
