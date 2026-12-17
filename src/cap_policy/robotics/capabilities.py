"""Single registry for capabilities exposed to generated robot programs.

This module is the model-facing source of truth for robot primitives, Python
skills, learned-model skills, and external tools. Runtime implementations may
live in their natural modules, but their public call contract and limits belong
here so CodeAgent can inspect one coherent capability description.
"""
from __future__ import annotations

import os
from copy import deepcopy
from typing import Any

from cap_policy import PACKAGE_ROOT, PROJECT_ROOT
from cap_policy.robotics.perception import CameraCalibration, estimate_red_cube
from cap_policy.robotics.primitives import PolicyRobot

SKILL_TABLE = [
    # {
    #     "name": "detect_red_cube",
    #     "kind": "python_skill",
    #     "implementation": "PolicySkills.detect_red_cube",
    #     "version": "1.0.0",
    #     "call": "skills.detect_red_cube(observation)",
    #     "purpose": "Estimate one visible red upright cube from the current RGB-D observation.",
    #     "input": "The return value of robot.observe() or robot.read_camera()",
    #     "returns": "Dictionary containing position, table_height, top_height, estimated_height and confidence.",
    #     "example": "target = skills.detect_red_cube(robot.observe())",
    #     "limits": "Only for a visible approximately upright red cube with a visible top; not general object recognition.",
    # },
    {
        "name": "segment_object",
        "kind": "external_model_skill",
        "tool_id": "sam3",
        "implementation": "ExternalPolicySkills.segment_object",
        "reference": "src/cap_policy/robotics/capabilities.py#segment_object",
        "model": {"name": "facebook/sam3.1", "revision": "daa63191845a41281374e725f4c9e51c7a824460"},
        "call": "skills.segment_object(observation, box_xyxy, min_score=0.3)",
        "purpose": "Refine a supplied target box into one visible-object mask using SAM3.1 image/video segmentation. Identify the target from RGB, using appearance references when available, then supply its box.",
        "input": "observation is the SAME camera capture used to locate the box, containing rgb as uint8 H x W x 3. Segmentation needs only RGB; depth_m and calibration are optional for this call. box_xyxy=[x0,y0,x1,y1] contains finite ORIGINAL RGB pixel edges (floats allowed), not normalized coordinates: 0<=x0<x1<=W, 0<=y0<y1<=H, right/bottom exclusive. Include the visible target and avoid neighboring objects. min_score is a finite number from 0 to 1. Only RGB and the numeric box are sent; no object name or language instruction is accepted.",
        "returns": "Dictionary with image_size [H,W], image_sha256, input_box_xyxy and instances containing zero or one candidate. Each candidate has mask (bool H x W aligned to the full input image), score, box_xyxy and area. Its name='box_target' is a generic label, not a recognized object class. The highest predicted mask-quality candidate passing min_score and overlapping the prompt box is returned; score is estimated mask IoU, not object identity confidence. No qualifying mask gives an empty list; RGB/box validation failures raise ValueError and service/model failures raise ToolError.",
        "example": (
            "def refine_target(frame, box_xyxy):\n"
            "    # Use the exact capture inspected to locate box_xyxy; do not recapture here.\n"
            "    result = skills.segment_object(frame, box_xyxy, min_score=0.3)\n"
            "    if not result['instances']:\n"
            "        raise RuntimeError('No target mask; inspect RGB and relocalize the box')\n"
            "    return result['instances'][0]['mask']"
        ),
    },
    {
        "name": "segment_object_text",
        "kind": "external_model_skill",
        "tool_id": "sam3",
        "version": "1.0.0",
        "implementation": "ExternalPolicySkills.segment_object_text",
        "reference": "src/cap_policy/robotics/capabilities.py#segment_object_text",
        "model": {"name": "facebook/sam3.1", "revision": "daa63191845a41281374e725f4c9e51c7a824460"},
        "call": "skills.segment_object_text(observation, description, min_score=0.3)",
        "purpose": "Segment visible objects directly from an RGB image and a text description using official SAM3.1 text grounding. No bounding box or language-generation model is needed.",
        "input": "observation is a camera capture with rgb as uint8 H x W x 3, or that RGB array itself. description is a nonblank string of at most 4096 characters describing the visible target, preferably a concise English noun phrase such as 'yellow banana'. Text is passed unchanged; no translation or instruction reasoning is performed. min_score is a finite number from 0 to 1. Depth and calibration are not required.",
        "returns": "Dictionary with image_size [H,W], image_sha256, prompt_type='text', input_description and instances sorted by descending score. Each instance has mask (bool H x W aligned to the full input image), score, box_xyxy (exclusive right/bottom pixel edges), area and name (the supplied description, not a verified class). Zero, one or multiple instances may match; an empty list means no match. Scores are SAM3 grounding scores, not calibrated identity probabilities. Invalid inputs raise ValueError; model/service failures raise ToolError.",
        "limits": "Does not uniquely identify repeated objects, recover hidden surfaces or output world coordinates. Check ambiguity before acting. Reconstruct geometry only with depth and calibration from the same capture; do not mix camera frames.",
        "example": (
            "def segment_target(frame, description):\n"
            "    result = skills.segment_object_text(frame, description, min_score=0.3)\n"
            "    if not result['instances']:\n"
            "        raise RuntimeError('No matching object mask')\n"
            "    return [item['mask'] for item in result['instances']]"
        ),
    },
]

EXTERNAL_TOOL_REGISTRY = {
    "sam3": {
        "installation_markers": (
            "external_tools/SAM3.1/.venv/bin/python",
            "external_tools/SAM3.1/model/sam3.1_multiplex.pt",
            "external_tools/SAM3.1/model/deployment.json",
        ),
        "environments": ("CAP_SAM31_URL", "CAP_SAM3_URL"),
        "skills": ("segment_object", "segment_object_text"),
        "runtime_adapter": "skillfactory.tools.integration.ExternalPolicySkills",
    },
}

# Action primitives: cause physical changes or movements
ACTION_PRIMITIVES = [
    {
        "name": "move_to",
        "call": "robot.move_to(position, *, tolerance=0.008); position: [x,y,z] meters in world frame",
        "purpose": "Translate the end-effector to XYZ in calibrated world coordinates while preserving the previously commanded orientation. Set orientation separately with rotate_to.",
        "returns": "None; the controller completed its movement attempt.",
        "example": "robot.move_to([x, y, z])",
    },
    {
        "name": "rotate_to",
        "call": "robot.rotate_to(quaternion_xyzw, *, orientation_tolerance=0.08, position_tolerance=0.008)",
        "purpose": "Rotate the end-effector to an absolute world-frame orientation while holding its measured position at call time. quaternion_xyzw is a finite nonzero quaternion [x,y,z,w], normalized internally; it is not a relative rotation. orientation_tolerance is 0.01-0.3 radians; position_tolerance is 0.001-0.03 meters. No collision avoidance or reachability guarantee is provided.",
        "returns": "None; returns only when both angular and positional errors are within tolerance. Position holding is approximate, not a fixed pivot constraint. Controller stalls raise RuntimeError; run-wide cancellation and control budgets still apply. Subsequent move_to calls preserve this commanded orientation.",
        "example": "robot.rotate_to([qx, qy, qz, qw]); robot.move_to([x, y, z])",
    },
    {
        "name": "open_gripper",
        "call": "robot.open_gripper(steps=20)",
        "purpose": "Hold the current pose and open the parallel gripper.",
        "returns": "None.",
        "example": "robot.open_gripper()",
    },
    {
        "name": "close_gripper",
        "call": "robot.close_gripper(steps=30)",
        "purpose": "Hold the current pose and close the parallel gripper.",
        "returns": "None; closing alone does not prove a grasp.",
        "example": "robot.close_gripper()",
    },
    {
        "name": "hold",
        "call": "robot.hold(steps=30)",
        "purpose": "Hold the current end-effector pose and gripper command while time advances.",
        "returns": "None.",
        "example": "robot.hold(steps=30)",
    },
]

# Other primitives: sensor reading and state observation
OTHER_PRIMITIVES = [
    {
        "name": "observe",
        "call": "robot.observe()",
        "purpose": "Read the current RGB-D frame, camera calibration and robot state.",
        "returns": (
            "Same rgb, depth_m, calibration and camera fields as robot.read_camera(), "
            "plus joint, gripper and end-effector state; "
            "see the read_camera entry for exact camera field shapes."
        ),
        "example": "observation = robot.observe()",
    },
    {
        "name": "read_camera",
        "call": "robot.read_camera()",
        "purpose": "Read the current RGB-D frame and fixed camera calibration.",
        "returns": (
            "Dictionary: rgb is a uint8 H×W×3 array; depth_m is a float H×W array "
            "of optical-axis distances in meters (invalid pixels may be NaN); "
            "calibration is a dict with intrinsics as a 3×3 numeric matrix "
            "(nested lists, NOT a dict of fx/fy/cx/cy), camera_to_world as a "
            "4×4 numeric matrix (nested lists), and width, height, name, near_m, far_m; "
            "camera is a dict of sensor evidence references. "
            "Matrix entries: fx=K[0,0], fy=K[1,1], cx=K[0,2], cy=K[1,2]."
        ),
        "example": (
            "frame = robot.read_camera(); "
            "K = np.asarray(frame['calibration']['intrinsics'], dtype=float); "
            "T = np.asarray(frame['calibration']['camera_to_world'], dtype=float); "
            "fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]"
        ),
    },
    {
        "name": "get_robot_state",
        "call": "robot.get_robot_state()",
        "purpose": "Read joint, gripper and end-effector feedback.",
        "returns": "Dictionary containing robot proprioception.",
        "example": "state = robot.get_robot_state()",
    },
]

PRIMITIVE_TABLE = ACTION_PRIMITIVES + OTHER_PRIMITIVES


# This aggregate is useful to registry browsers. The model prompt still gets
# ``primitives`` and ``skills`` separately because generated programs call them
# through different objects.
CAPABILITY_REGISTRY = {
    "skills": SKILL_TABLE,
    "primitives": PRIMITIVE_TABLE,
    "external_tools": EXTERNAL_TOOL_REGISTRY,
}


class PolicySkills:
    """Built-in skills passed to generated programs as ``skills``."""

    __slots__ = ("detect_red_cube",)

    def __init__(self, *, event_queue=None):
        def detect_red_cube(observation: dict[str, Any]) -> dict[str, Any]:
            calibration = CameraCalibration(**observation["calibration"])
            result = estimate_red_cube(observation["rgb"], observation["depth_m"], calibration)
            result.update(skill="detect_red_cube", skill_version="1.0.0")
            if event_queue is not None:
                from cap_policy.runtime.runtime_support import _emit
                _emit(event_queue, "skill", "red cube skill returned a visual estimate",
                      phase="perception", data={"skill": "detect_red_cube",
                      "camera": observation.get("camera", {}), "perception": result})
            return result

        self.detect_red_cube = detect_red_cube


def skill_table(*, enabled_tools=None, primitives=None) -> list[dict[str, Any]]:
    """Return skills whose backends are available in this deployment.

    With no explicit override, external tools are discovered from their
    deployment markers or a configured remote service URL. Passing
    ``enabled_tools`` remains useful for isolated tests and adapters.
    ``primitives`` limits camera examples to this deployment's advertised sensors.
    """
    enabled = (installed_external_tools() if enabled_tools is None else set(enabled_tools))
    table = [deepcopy(item) for item in SKILL_TABLE
             if item.get("tool_id") is None or item["tool_id"] in enabled]
    available = {item['name'] for item in (primitive_table() if primitives is None else primitives)}
    cameras = [f'robot.{name}()' for name in (
        'read_camera', 'read_agentview_rgbd', 'read_wrist_rgbd') if name in available]
    for item in table:
        if item.get('tool_id') == 'sam3' and cameras:
            item['input'] += (' Capture using ' + ', '.join(cameras) +
                              '; camera options must be supported by the listed primitives.')
    return table


def installed_external_tools() -> set[str]:
    """Find external tools installed locally or configured as remote services."""
    result = set()
    for tool_id, registration in EXTERNAL_TOOL_REGISTRY.items():
        markers = registration["installation_markers"]
        local = all((PROJECT_ROOT / marker).is_file() for marker in markers)
        remote = any(os.environ.get(name) for name in registration.get(
            "environments", (registration.get("environment", ""),)))
        if local or remote:
            result.add(tool_id)
    return result


def ensure_external_tool_registered(tool_id: str) -> dict[str, Any]:
    """Validate a project-owned registration before an external tool is installed."""
    try:
        registration = EXTERNAL_TOOL_REGISTRY[tool_id]
    except KeyError as exc:
        raise RuntimeError(
            f"External tool {tool_id!r} has no project capability registration. "
            "Add it to cap_policy.robotics.capabilities first."
        ) from exc
    registered_skills = {item.get("name") for item in SKILL_TABLE
                         if item.get("tool_id") == tool_id}
    missing = set(registration["skills"]) - registered_skills
    if missing:
        raise RuntimeError(
            f"External tool {tool_id!r} is missing skill registrations: {sorted(missing)}"
        )
    return deepcopy(registration)


def external_tool_enabled(tool_id: str) -> bool:
    return tool_id in installed_external_tools()


def runtime_skills(*, event_queue=None, evidence_dir=None, step_id=None):
    """Create the runtime skill object selected by the installed capability set."""
    if external_tool_enabled("sam3"):
        try:
            from skillfactory.tools.integration import ExternalPolicySkills
        except (ImportError, ModuleNotFoundError):
            pass
        else:
            return ExternalPolicySkills(event_queue=event_queue, evidence_dir=evidence_dir,
                                        step_id=step_id)
    return PolicySkills(event_queue=event_queue)


def primitive_table(*, wrist_rgb=False, wrist_rgbd=False) -> list[dict[str, str]]:
    table = deepcopy(PRIMITIVE_TABLE)
    if wrist_rgb:
        camera = next(item for item in table if item['name'] == 'read_camera')
        camera['call'] = "robot.read_camera(camera=None); camera='wrist' selects optional wrist RGB"
        camera['purpose'] += ' Optional wrist view supports visual identification.'
        camera['returns'] += (
            " With camera='wrist': rgb is uint8[512,512,3], width/height are 512, "
            "control_steps is the capture tick, and camera contains evidence references. "
            "Wrist provides NO depth_m or calibration. Fixed depth_m aligns only with fixed RGB; "
            "never use wrist pixel coordinates to index fixed depth or assume cross-view identity. "
            "Sensor errors have code camera_disabled, camera_unsupported or camera_read_failed."
        )
        camera['example'] += "; wrist = robot.read_camera(camera='wrist'); rgb = wrist['rgb']"
        if wrist_rgbd:
            camera['call'] = "robot.read_camera(camera=None); camera='wrist' selects eye-in-hand RGB-D"
            camera['purpose'] += ' Calibrated wrist depth supports world-coordinate reconstruction.'
            camera['returns'] = camera['returns'].replace(
                'Wrist provides NO depth_m or calibration.',
                "Calibrated wrist additionally returns depth_m (float[512,512], optical-axis meters) "
                "and calibration in the same format as fixed RGB-D. Its camera_to_world is derived "
                "from joint encoders and the fixed camera mount at control_steps. Use this frame's "
                "own depth, intrinsics and transform to reconstruct world XYZ before move_to. "
                "Pixel centers are (u+0.5,v+0.5). Refresh after moving; never reuse an old wrist pose. "
                "If depth fails, RGB remains available but depth_m/calibration are absent; check fields.")
    for camera, method in [('agentview', 'read_agentview_rgbd'), *([('wrist', 'read_wrist_rgbd')] if wrist_rgbd else [])]:
        entry = dict(PRIMITIVE_TABLE[1])
        entry.update(name=method, call=f'robot.{method}()',
                     purpose=f'Read aligned {camera} RGB, metric depth_m and same-capture calibration.',
                     example=f"frame = robot.{method}()")
        if camera == 'wrist':
            entry['returns'] += (' RGB is uint8[512,512,3] and depth_m is float[512,512]. '
                                 'Wrist calibration is recomputed from encoder FK at the capture tick; '
                                 'refresh RGB-D and calibration after motion. Missing wrist depth raises a sensor error.')
        table.append(entry)
    return table


def interface_context(*, wrist_rgb=False, wrist_rgbd=False) -> dict:
    primitives = primitive_table(wrist_rgb=wrist_rgb, wrist_rgbd=wrist_rgbd)
    return {"primitives": primitives,
            "skills": skill_table(primitives=primitives),
            "robot_description": verification_robot_description(wrist_rgb=wrist_rgb, wrist_rgbd=wrist_rgbd)}


__all__ = [
    "ACTION_PRIMITIVES",
    "CAPABILITY_REGISTRY",
    "EXTERNAL_TOOL_REGISTRY",
    "OTHER_PRIMITIVES",
    "PRIMITIVE_TABLE",
    "SKILL_TABLE",
    "PolicyRobot",
    "PolicySkills",
    "ensure_external_tool_registered",
    "external_tool_enabled",
    "installed_external_tools",
    "interface_context",
    "primitive_table",
    "runtime_skills",
    "skill_table",
]


def verification_robot_description(*, wrist_rgb=False, wrist_rgbd=False) -> dict:
    """Fixed metadata for this deployment's adapter, not universal prompt text.

    Other robot adapters must supply their own description to VerificationService.
    """
    import json
    geometry = json.loads((PACKAGE_ROOT / "assets/panda_gripper_geometry.json").read_text())
    table = primitive_table(wrist_rgb=wrist_rgb, wrist_rgbd=wrist_rgbd)
    return {"capabilities": table, "geometry": [
        {"name": "controlled_reference", "description": geometry["eef_frame"]},
        {"name": "interaction_reference", "description": geometry["nominal_grasp_reference_description"]},
        {"name": "clearance", "description": geometry["world_clearance"]},
        {"name": "contact_pad_center", "frame": "eef", "units": "meters",
         "values": [0.0, 0.0, geometry["contact_pad_center_z_eef"]]},
        {"name": "contact_pad_half_size", "frame": "eef", "units": "meters",
         "values": geometry["contact_pad_half_size_eef"]},
        {"name": "full_open_inner_pad_gap", "units": "meters",
         "values": [geometry["full_open_inner_pad_gap"]]},
        {"name": "collision_bounds_min", "frame": "eef", "units": "meters",
         "values": geometry["collision_aabb_eef"]["minimum"]},
        {"name": "collision_bounds_max", "frame": "eef", "units": "meters",
         "values": geometry["collision_aabb_eef"]["maximum"]},
        {"name": "limits_of_inference", "description": " ".join(geometry["limitations"]) +
         " The enclosing box includes empty space between fingers and the swept jaw range; a target point inside it is not proof of collision. Intended finger-object contact is part of grasping. Bounds-based rejection does not establish that the task is impossible."},
    ]}
