"""Validated image transport for the separately deployed segmentation service."""
from __future__ import annotations

import base64
import hashlib
import io

import httpx
import numpy as np
from PIL import Image

MAX_PIXELS = 2048 * 2048
MAX_IMAGE_BYTES = 16 * 1024 * 1024


class ToolError(RuntimeError):
    """External inference is unavailable or returned an invalid result."""


def encode_jpeg(array):
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format='JPEG', quality=92)
    return stream.getvalue()


def encode_png(array):
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format='PNG')
    return stream.getvalue()


def decode_image(value, *, mask=False):
    if not isinstance(value, str) or len(value) > MAX_IMAGE_BYTES * 4 // 3 + 4:
        raise ValueError('Image payload is missing or too large')
    raw = base64.b64decode(value, validate=True)
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError('Image payload is too large')
    with Image.open(io.BytesIO(raw)) as image:
        if image.format not in {'PNG', 'JPEG'} or not 0 < image.width * image.height <= MAX_PIXELS:
            raise ValueError('Expected a PNG or JPEG image of at most 2048 x 2048 pixels')
        if mask and (image.format != 'PNG' or image.mode not in {'1', 'L'}):
            raise ValueError('Expected a binary or grayscale mask PNG')
        result = np.array(image if mask else image.convert('RGB'))
    if mask and result.dtype != bool:
        if np.any((result != 0) & (result != 255)):
            raise ValueError('Mask PNG must contain only 0 and 255')
        result = result.astype(bool)
    return result, raw


def decode_png(value, *, mask=False):
    """Decode a mask PNG or a legacy image payload."""
    return decode_image(value, mask=mask)


def validate_rgb(rgb):
    value = np.asarray(rgb)
    if (value.dtype != np.uint8 or value.ndim != 3 or value.shape[2] != 3
            or not 0 < value.shape[0] * value.shape[1] <= MAX_PIXELS):
        raise ValueError('RGB must be a nonempty uint8 H x W x 3 array, at most 4M pixels')
    return value


def validate_box(box_xyxy, image_shape):
    """Validate original-image pixel edges, never silently clip or rescale a box."""
    if isinstance(box_xyxy, (list, tuple)) and any(
            isinstance(value, (bool, np.bool_)) for value in box_xyxy):
        raise ValueError('box_xyxy must contain four finite numeric pixel coordinates')
    box = np.asarray(box_xyxy)
    if (box.shape != (4,) or box.dtype.kind not in 'iuf'
            or not np.isfinite(box).all()):
        raise ValueError('box_xyxy must contain four finite numeric pixel coordinates')
    x0, y0, x1, y1 = box.astype(float).tolist()
    height, width = image_shape[:2]
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError('box_xyxy must satisfy 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H')
    return [x0, y0, x1, y1]


class SegmentationClient:
    tool_name = 'Segmentation'
    expected_model = None

    def __init__(self, url, *, timeout=180, startup_timeout=180, transport=None):
        self.url = url.rstrip('/')
        self.timeout, self.transport = timeout, transport
        self.startup_timeout = startup_timeout

    def segment(self, rgb, instruction, *, min_score=0.3):
        """Request instance masks for a text prompt."""
        rgb = validate_rgb(rgb)
        if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 4096:
            raise ValueError('Instruction must contain 1..4096 characters')
        return self._segment(rgb, {'instruction': instruction}, '/v1/segment', min_score)

    def segment_box(self, rgb, box_xyxy, *, min_score=0.3):
        rgb = validate_rgb(rgb)
        box = validate_box(box_xyxy, rgb.shape)
        return self._segment(rgb, {'box_xyxy': box}, '/v1/segment/box', min_score)

    def _segment(self, rgb, prompt, endpoint, min_score):
        if isinstance(min_score, bool) or not 0 <= min_score <= 1:
            raise ValueError('min_score must be between 0 and 1')
        raw = encode_jpeg(rgb)
        fingerprint = hashlib.sha256(raw).hexdigest()
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport,
                              trust_env=False) as client:
                payload = {
                    'image_jpeg': base64.b64encode(raw).decode('ascii'),
                    **prompt, 'min_score': min_score}
                try:
                    response = client.post(self.url + endpoint, json=payload)
                except httpx.ConnectError:
                    if not self._ensure_service():
                        raise
                    response = client.post(self.url + endpoint, json=payload)
            if response.is_error:
                if endpoint.endswith('/box') and response.status_code == 404:
                    raise ToolError('The running service has no box endpoint; restart it with '
                                    'the updated skillfactory.tools server')
                raise ToolError(f'{self.tool_name} HTTP {response.status_code}: {response.text[:500]}')
            result = response.json()
            height, width = rgb.shape[:2]
            if not isinstance(result, dict):
                raise TypeError('Expected a JSON object response')
            if self.expected_model is not None and (
                    result.get('model'), result.get('model_revision')) != self.expected_model:
                raise ValueError('Unexpected model identity or revision')
            if (result['schema_version'] != 1 or result['image_sha256'] != fingerprint
                    or result['image_size'] != [height, width]
                    or not isinstance(result['text'], str)
                    or not isinstance(result['instances'], list)
                    or len(result['instances']) > 256):
                raise ValueError('Image identity, size or response schema does not match')
            if 'box_xyxy' in prompt and (result.get('prompt_type') != 'box'
                    or result.get('input_box_xyxy') != prompt['box_xyxy']
                    or len(result['instances']) > 1):
                raise ValueError('Box prompt identity or response schema does not match')
            for item in result['instances']:
                if not isinstance(item, dict):
                    raise TypeError('Expected an instance object')
                mask, _ = decode_png(item.pop('mask_png'), mask=True)
                if mask.shape != (height, width) or not mask.any():
                    raise ValueError('Mask is empty or does not align with the input RGB')
                score = item['score']
                if (not isinstance(score, (float, int)) or isinstance(score, bool)
                        or not np.isfinite(score) or not min_score <= score <= 1
                        or not isinstance(item['name'], str)):
                    raise ValueError('Invalid instance metadata')
                rows, cols = np.nonzero(mask)
                box = [int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1]
                if item['box_xyxy'] != box or item['area'] != int(mask.sum()):
                    raise ValueError('Mask geometry does not match its metadata')
                item['mask'] = mask
            return result
        except ToolError:
            raise
        except (httpx.HTTPError, ValueError, KeyError, TypeError, OSError) as exc:
            raise ToolError(f'{self.tool_name} request failed: {exc}') from exc

    def _ensure_service(self):
        return False


def mask_points(observation, mask):
    """Visible surface points in calibrated world meters, using this capture only."""
    from cap_policy.robotics.perception import CameraCalibration, unproject_depth

    rgb = validate_rgb(observation['rgb'])
    mask = np.asarray(mask)
    depth = np.asarray(observation['depth_m'])
    if mask.dtype != bool or mask.shape != rgb.shape[:2] or depth.shape != mask.shape:
        raise ValueError('Mask, RGB and metric depth must align from the same camera capture')
    calibration = CameraCalibration(**observation['calibration'])
    cloud = unproject_depth(depth, calibration)
    return cloud[mask & np.isfinite(cloud).all(axis=-1)]
