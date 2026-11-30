"""Platform observation settings and validated optional wrist evidence.

Deployment configuration and provenance stay local. Only validated image labels
cross model boundaries. Missing legacy configuration means the original workflow.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import threading
import uuid
from pathlib import Path, PurePosixPath

from cap_policy import PROJECT_ROOT

WRIST_SENSOR = "robot0_eye_in_hand"
WRIST_SIZE = 512
MAX_IMAGE_BYTES = 4_000_000
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config/observation.json"


def observation_config(value=None):
    if value is None:
        return {"schema_version": 1, "wrist_rgb_enabled": False}
    if (not isinstance(value, dict) or set(value) != {"schema_version", "wrist_rgb_enabled"}
            or type(value["schema_version"]) is not int or value["schema_version"] != 1
            or type(value["wrist_rgb_enabled"]) is not bool):
        raise ValueError("观测配置必须为 schema_version=1 和布尔 wrist_rgb_enabled。")
    return dict(value)


def requested_visual_mode(config):
    return "fixed_plus_wrist_rgb" if observation_config(config)["wrist_rgb_enabled"] else "single_view"


def actual_visual_mode(images):
    if not images:
        return "no_images"
    if any(i.get("camera") == "wrist" and i.get("kind") in {"depth", "depth_visualization"} for i in images):
        return "fixed_plus_wrist_rgbd"
    return "fixed_plus_wrist_rgb" if any(i.get("camera") == "wrist" for i in images) else "single_view"


class ObservationSettings:
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else DEFAULT_SETTINGS_PATH
        self.lock = threading.RLock()

    def get(self):
        with self.lock:
            if not self.path.exists():
                return observation_config({"schema_version": 1, "wrist_rgb_enabled": True})
            try:
                value = json.loads(self.path.read_text())
                return observation_config({} if value is None else value)
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError("无法读取平台观测配置。") from exc

    def set(self, enabled):
        config = observation_config({"schema_version": 1, "wrist_rgb_enabled": enabled})
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(self.path.name + "." + uuid.uuid4().hex + ".tmp")
            try:
                temporary.write_text(json.dumps(config, indent=2) + "\n")
                temporary.replace(self.path)
            finally:
                temporary.unlink(missing_ok=True)
        return config


def wrist_supported(capabilities):
    return (isinstance(capabilities, dict)
            and isinstance(capabilities.get("wrist_rgb"), dict)
            and capabilities["wrist_rgb"].get("supported") is True)


def camera_capabilities(adapter, env):
    provider = getattr(adapter, "camera_capabilities", None)
    return provider(env) if provider else {"wrist_rgb": {"supported": False}}


class CameraSensorError(RuntimeError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(f"{code}: {message}")


def load_wrist_image(root, snapshot, *, run_id, namespace="sensors", enabled=False,
                     supported=False):
    """Return (validated JPEG bytes or None, local availability/provenance).

    root is a run directory, or its retained/ snapshot root. Never load an
    optional image before validating its path and capture binding.
    """
    if not enabled:
        return None, {"status": "disabled"}
    if not supported:
        return None, {"status": "unsupported"}
    unavailable = {"status": "unavailable"}
    try:
        entry = snapshot.get("additional_cameras", {}).get("wrist")
        if not isinstance(entry, dict) or entry.get("status") != "available":
            return None, {**unavailable, "reason": "Wrist RGB was not captured."}
        if (entry.get("name") != "wrist" or entry.get("sensor_name") != WRIST_SENSOR
                or entry.get("source_run_id") != run_id
                or entry.get("sensor_namespace") != namespace
                or type(entry.get("control_steps")) is not int
                or entry["control_steps"] != snapshot.get("control_steps")
                or type(entry.get("width")) is not int or entry["width"] != WRIST_SIZE
                or type(entry.get("height")) is not int or entry["height"] != WRIST_SIZE):
            raise ValueError("Wrist capture provenance is invalid.")
        reference, expected_hash = entry.get("rgb_ref"), entry.get("sha256")
        if (not isinstance(reference, str) or not isinstance(expected_hash, str)
                or not re.fullmatch(r"[0-9a-f]{64}", expected_hash)):
            raise ValueError("Wrist capture reference or hash is invalid.")
        relative = PurePosixPath(reference)
        if (len(relative.parts) != 2 or relative.parts[0] != "sensors"
                or relative.suffix != ".jpg" or relative.name in {".", ".."}
                or "\\" in reference):
            raise ValueError("Wrist image must be a sensor JPEG.")
        root = Path(root).resolve()
        path = (root / reference).resolve()
        # Protect both the run boundary and the sensors namespace, including symlinks.
        if root / "sensors" not in path.parents:
            raise ValueError("Wrist image escapes its sensor directory.")
        with path.open("rb") as stream:
            payload = stream.read(MAX_IMAGE_BYTES + 1)
        if len(payload) > MAX_IMAGE_BYTES:
            raise ValueError("Wrist JPEG exceeds its size limit.")
        if hashlib.sha256(payload).hexdigest() != expected_hash:
            raise ValueError("Wrist JPEG hash does not match its capture.")
        from PIL import Image
        with Image.open(io.BytesIO(payload)) as image:
            if image.format != "JPEG" or image.size != (WRIST_SIZE, WRIST_SIZE):
                raise ValueError("Wrist JPEG must be 512 by 512 pixels.")
            image.verify()
        return payload, {"status": "available", "camera": "wrist", "artifact_ref": reference,
                         "sha256": expected_hash, "control_steps": entry["control_steps"],
                         "source_run_id": run_id, "sensor_namespace": namespace,
                         "width": WRIST_SIZE, "height": WRIST_SIZE}
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        # Do not copy arbitrary exception text (paths or source metadata) into inputs.
        return None, {**unavailable, "reason": "Wrist RGB failed file or provenance validation."}


def load_wrist_depth(root, snapshot, *, run_id, namespace="sensors", enabled=False,
                     supported=False):
    """Load a depth preview only with its validated same-tick metric data and pose.

    Historical RGB-only captures remain valid, but cannot claim metric depth.
    """
    _, rgb = load_wrist_image(root, snapshot, run_id=run_id, namespace=namespace,
                             enabled=enabled, supported=supported)
    if rgb['status'] != 'available':
        return None, rgb
    try:
        import numpy as np
        from PIL import Image

        from cap_policy.robotics.perception import CameraCalibration

        entry = snapshot['additional_cameras']['wrist']
        if entry.get('depth_status') != 'available':
            return None, {'status': 'unavailable', 'reason': 'Wrist depth was not captured.'}
        root = Path(root).resolve()
        payloads = {}
        for kind, suffix, limit in [('depth_preview', '.jpg', MAX_IMAGE_BYTES),
                                    ('depth', '.npy', 2_000_000),
                                    ('calibration', '.json', 64_000)]:
            reference, digest = entry.get(kind + '_ref'), entry.get(kind + '_sha256')
            if (not isinstance(reference, str) or not isinstance(digest, str)
                    or not re.fullmatch(r'[0-9a-f]{64}', digest)):
                raise ValueError('Invalid wrist depth reference')
            relative = PurePosixPath(reference)
            path = (root / reference).resolve()
            if (len(relative.parts) != 2 or relative.parts[0] != 'sensors'
                    or relative.suffix != suffix or '\\' in reference
                    or root / 'sensors' not in path.parents):
                raise ValueError('Wrist depth escapes sensor directory')
            with path.open('rb') as stream:
                payload = stream.read(limit + 1)
            if len(payload) > limit or hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError('Invalid wrist depth file or hash')
            payloads[kind] = payload
        with Image.open(io.BytesIO(payloads['depth_preview'])) as image:
            if image.format != 'JPEG' or image.size != (WRIST_SIZE, WRIST_SIZE):
                raise ValueError('Invalid wrist depth preview dimensions')
            image.verify()
        depth = np.load(io.BytesIO(payloads['depth']), allow_pickle=False)
        if (depth.shape != (WRIST_SIZE, WRIST_SIZE) or depth.dtype != np.dtype('float32')
                or np.isinf(depth).any() or (np.isfinite(depth) & (depth <= 0)).any()
                or not np.isfinite(depth).any()):
            raise ValueError('Invalid wrist metric depth')
        document = json.loads(payloads['calibration'])
        if (type(document.get('control_steps')) is not int
                or document['control_steps'] != entry['control_steps']
                or document.get('source_run_id') != run_id
                or document.get('sensor_namespace') != namespace
                or document.get('pose_source') != 'joint_encoders_and_fixed_eye_in_hand_mount'):
            raise ValueError('Wrist calibration capture binding differs')
        calibration = CameraCalibration(**document['calibration'])
        if (calibration.name != WRIST_SENSOR or calibration.width != WRIST_SIZE
                or calibration.height != WRIST_SIZE):
            raise ValueError('Invalid wrist calibration dimensions')
        return payloads['depth_preview'], {
            **rgb, 'artifact_ref': entry['depth_preview_ref'],
            'sha256': entry['depth_preview_sha256'],
            'depth_ref': entry['depth_ref'], 'depth_sha256': entry['depth_sha256'],
            'calibration_ref': entry['calibration_ref'],
            'calibration_sha256': entry['calibration_sha256'],
            'pose_source': document['pose_source']}
    except (OSError, ValueError, TypeError, AttributeError, KeyError, EOFError, OverflowError):
        return None, {'status': 'unavailable',
                      'reason': 'Wrist depth failed file, metric data or calibration validation.'}


def wrist_depth_supported(capabilities):
    return (wrist_supported(capabilities) and isinstance(capabilities.get('wrist_rgbd'), dict)
            and capabilities['wrist_rgbd'].get('supported') is True)
