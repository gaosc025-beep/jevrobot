"""First benchmark and the machine-readable API contract used by the workbench."""

from copy import deepcopy

TASKS = [
    {
        "id": f"lift_seed_{seed}",
        "title": f"抓起方块 · 场景 {index}",
        "description": "用 Panda 机械臂抓住桌上的红色方块并抬起。三个场景是同一个任务的不同固定初始布局。",
        "language": "Grasp the red cube on the table with the Panda robot and lift it.",
        "default_seed": seed,
        "success_description": "结束时方块中心高于桌面 4 厘米（robosuite 1.5.2 Lift 原生成功条件）；程序另抬高约 20 厘米并保持。",
        "environment": {"adapter": "panda_tabletop", "scene": "Lift", "evaluator": "lift"},
        "demo_program": "lift_cube",
        "robot": "Panda",
    }
    for index, seed in enumerate((7, 17, 37), 1)
]

TASKS.append({
    "id": "reach_above_cube_seed_7", "title": "移动到方块上方 · 不抓取",
    "description": "通过相机定位红色方块，将夹爪移动到其上方并保持，不接触物体。",
    "language": "Move the gripper above the red cube and hold without touching or grasping it.",
    "default_seed": 7,
    "success_description": "末端水平偏差小于2.5厘米，位于方块上方8–20厘米（仅独立评测使用真值）。",
    "environment": {"adapter": "panda_tabletop", "scene": "Lift", "evaluator": "reach_above_cube"},
    "demo_program": "reach_above_cube", "robot": "Panda",
})


_SOURCE = {
    "source": "platform_wrapper",
    "source_label": "本项目平台封装（底层调用 robosuite / MuJoCo）",
    "implementation": "cap_policy.robotics.primitives.RobotPrimitives",
    "capability_kind": "platform_primitive",
}
_STEPS = {
    "name": "steps",
    "type": "int",
    "unit": "控制步（20 Hz）",
    "description": "保持控制的步数，范围 1–200；仍受本次运行总步数与停止信号限制。",
}
PRIMITIVES = [
    {
        "name": "read_camera", **_SOURCE,
        "signature": "robot.read_camera(camera=None) -> dict",
        "description": "默认读取固定 RGB-D；实验启用且环境支持时，可用 camera=\"wrist\" 读取腕部 RGB。",
        "parameters": [{"name": "camera", "type": "str | None", "default": None,
                        "description": "None 为现有固定 RGB-D；wrist 为可选 512×512 腕部 RGB。"}],
        "returns": {"fields": {"rgb": "uint8[H,W,3]，RGB",
                               "depth_m": "float[H,W]，米制光轴深度",
                               "calibration": "固定内外参", "camera": "证据文件引用"}},
        "example": 'frame = robot.read_camera()\nrgb = frame["rgb"]',
        "limitations": "腕部返回 RGB、尺寸、控制步与证据引用，没有 depth_m 或 calibration。腕部像素不能索引固定深度。无分割、物体身份或真值坐标。",
    },
    {
        "name": "observe",
        "signature": "robot.observe() -> dict",
        **_SOURCE,
        "description": "通用传感器读取：RGB-D、机械臂/夹爪编码器与 FK 状态。不识别任何物体，所有任务使用相同返回格式。",
        "underlying_api": ["SensorDriver.read_rgbd", "SensorDriver.read_encoders", "PandaKinematics.forward"],
        "parameters": [],
        "returns": {"type": "dict", "fields": {
            "rgb": "uint8[H,W,3] RGB 副本", "depth_m": "float[H,W] 米制光轴深度副本",
            "calibration": "固定相机内外参", "camera": "传感器证据引用",
            "robot_state_fields": "get_robot_state 的全部字段",
            }},
        "example": 'observation = robot.observe()\nrgb = observation["rgb"]\njoints = observation["joint_positions"]',
        "limitations": "不返回物体身份、物体坐标或任务成功标志。是项目对平台传感器 API 的统一封装，不是 Panda 原生 SDK 方法。",
    },
    {
        "name": "get_robot_state",
        "signature": "robot.get_robot_state() -> dict",
        **_SOURCE,
        "description": "只读取机器人自身关节与夹爪编码器；末端位置姿态由固定机器人几何和安装标定计算。",
        "underlying_api": [
            "SensorDriver.read_encoders()",
            "PandaKinematics.forward(joint_positions)",
        ],
        "parameters": [],
        "returns": {
            "type": "dict",
            "fields": {
                "control_steps": "int：已执行控制步数，包含初始静置",
                "joint_positions": "list[float, 7]：机械臂编码器角度，弧度",
                "joint_velocities": "list[float, 7]：机械臂编码器角速度，弧度/秒",
                "gripper_positions": "list[float, 2]：夹爪编码器位置，米",
                "gripper_velocities": "list[float, 2]：夹爪编码器速度，米/秒",
                "eef_position": "list[float, 3]：FK 计算的末端位置，标定世界坐标，米",
                "eef_quaternion_xyzw": "list[float, 4]：FK 计算的末端姿态，XYZW",
                "gripper_command": "open / closed：最后指令，不能证明抓住了物体",
                "robot_state_source": "joint_encoders_and_fixed_robot_kinematics",
                "coordinate_frame": "calibrated_world",
            },
        },
        "example": 'state = robot.get_robot_state()\njoints = state["joint_positions"]',
        "limitations": "不观察外部物体，不读取末端 site 真值，不验证任务。机器人型号、安装位置或工具改变后必须重新标定。",
    },
    {
        "name": "move_to",
        "signature": "robot.move_to(position, *, tolerance=0.008) -> None",
        **_SOURCE,
        "description": "通过 OSC_POSE 控制器与连续物理步移动末端位置，保持此前设定的末端朝向；改变朝向使用 rotate_to。",
        "underlying_api": ["robosuite OSC_POSE（world-frame delta）", "env.step(action)"],
        "parameters": [
            {
                "name": "position",
                "type": "sequence[float, 3]",
                "default": None,
                "unit": "米，标定世界坐标",
                "description": "目标 [x, y, z]，必须为三个有限数值；必填。",
            },
            {
                "name": "tolerance",
                "type": "float",
                "default": 0.008,
                "unit": "米",
                "description": "末端到目标的欧氏距离容差，范围 0.001–0.03。",
            },
        ],
        "returns": {"type": "None", "description": "末端位置进入容差后返回；不等于任务完成。"},
        "example": "robot.move_to([x, y, z + 0.16])",
        "limitations": "支持已标定 Panda Lift / LIBERO 场景，不施加项目自设的 XYZ 工作区边界。保持此前设定朝向不等于保证严格朝下；不做路径规划、碰撞避让或动态可达性保证。受运行总步数、停止信号及未收敛检测限制。",
    },
    {
        "name": "rotate_to", **_SOURCE,
        "signature": "robot.rotate_to(quaternion_xyzw, *, orientation_tolerance=0.08, position_tolerance=0.008) -> None",
        "description": "旋转到世界坐标系下的绝对目标朝向，同时闭环保持调用时的末端位置。后续 move_to 保持该朝向。",
        "underlying_api": ["robosuite OSC_POSE（world-frame delta）", "env.step(action)"],
        "parameters": [
            {"name": "quaternion_xyzw", "type": "sequence[float, 4]",
             "description": "绝对目标四元数 [x,y,z,w]，必须有限且非零；内部归一化，不是相对旋转。"},
            {"name": "orientation_tolerance", "type": "float", "default": 0.08,
             "unit": "弧度", "description": "朝向误差容差，范围 0.01–0.3。"},
            {"name": "position_tolerance", "type": "float", "default": 0.008,
             "unit": "米", "description": "相对调用时位置的误差容差，范围 0.001–0.03。"},
        ],
        "returns": {"type": "None", "description": "位置和朝向均进入容差后返回；不等于任务完成。"},
        "example": "robot.rotate_to([qx, qy, qz, qw])\nrobot.move_to([x, y, z])",
        "limitations": "位置保持有误差，不是严格固定旋转支点；不做碰撞避让、路径规划或可达性保证。受运行总步数、停止信号及未收敛检测限制。",
    },
    {
        "name": "open_gripper",
        "signature": "robot.open_gripper(*, steps=20) -> None",
        **_SOURCE,
        "description": "给夹爪开指令，同时用闭环位置控制保持调用时的末端位置。",
        "underlying_api": ["PandaGripper 1-DOF 控制（-1 = open）", "env.step(action)"],
        "parameters": [{**_STEPS, "default": 20}],
        "returns": {"type": "None", "description": "执行完指定物理控制步后返回。"},
        "example": "robot.open_gripper()",
        "limitations": "不保证完全打开或物体已释放；夹爪位置要重新读取编码器，释放状态需独立感知判断。机器人可以因接触力产生小幅位置误差。",
    },
    {
        "name": "close_gripper",
        "signature": "robot.close_gripper(*, steps=30) -> None",
        **_SOURCE,
        "description": "给夹爪闭指令，同时用闭环位置控制保持调用时的末端位置；抓取依赖真实接触。",
        "underlying_api": ["PandaGripper 1-DOF 控制（+1 = closed）", "env.step(action)"],
        "parameters": [{**_STEPS, "default": 30}],
        "returns": {"type": "None", "description": "执行完指定物理控制步后返回；不报告是否抓住。"},
        "example": "robot.close_gripper(steps=30)",
        "limitations": "关闭指令不是抓取成功保证。没有物体绑定、瞬移或直接改物体位姿；可能抓空、滑落或受接触阻挡。",
    },
    {
        "name": "hold",
        "signature": "robot.hold(*, steps=30) -> None",
        **_SOURCE,
        "description": "继续物理仿真，以闭环控制保持调用时的末端位置、此前设定的朝向和最后夹爪指令。",
        "underlying_api": ["robosuite OSC_POSE + gripper controller", "env.step(action)"],
        "parameters": [{**_STEPS, "default": 30}],
        "returns": {"type": "None", "description": "执行完指定物理控制步后返回。"},
        "example": "robot.hold(steps=30)",
        "limitations": "保持控制不冻结物理世界，也不保证物体不会滑落；需要随后读取状态验证。",
    },
]


def get_task(task_id: str) -> dict:
    """Return a detached descriptor so callers cannot mutate the benchmark."""
    for task in TASKS:
        if task["id"] == task_id:
            return deepcopy(task)
    raise ValueError(f"未知任务: {task_id}")
