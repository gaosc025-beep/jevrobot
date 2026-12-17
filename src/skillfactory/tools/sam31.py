"""SAM 3.1 video segmentation service identity and client."""
from __future__ import annotations

import base64
import hashlib
import os
from uuid import UUID

import httpx
import numpy as np
from skillfactory.tools.segmentation import (
    SegmentationClient,
    ToolError,
    decode_png,
    encode_jpeg,
    encode_png,
    validate_rgb,
)

MODEL_ID = 'facebook/sam3.1'
MODEL_REVISION = 'daa63191845a41281374e725f4c9e51c7a824460'
SOURCE_REVISION = '31cb7e624e4fe95301b1be1d4e809111593d2e45'
DEFAULT_URL = 'http://127.0.0.1:18768'
TRACKING_ENDPOINT = '/v1/tracking/sessions'


def validate_description(description):
    if (not isinstance(description, str) or not description.strip()
            or len(description) > 4096):
        raise ValueError('Description must contain 1..4096 characters')
    return description


def _encoded_rgb(rgb):
    raw = encode_jpeg(rgb)
    return base64.b64encode(raw).decode('ascii'), hashlib.sha256(raw).hexdigest()


class Sam31TrackingSession:
    def __init__(self, owner, http, session_id, shape, ids):
        self.owner, self.http, self.id = owner, http, session_id
        self.shape, self.ids = shape, frozenset(ids)
        self.frame_index = 0
        self.closed = False

    def update(self, rgb):
        rgb = validate_rgb(rgb)
        if self.closed or rgb.shape != self.shape:
            raise ToolError('SAM3.1 tracking session is closed or the RGB dimensions changed')
        image, digest = _encoded_rgb(rgb)
        index = self.frame_index + 1
        try:
            response = self.http.post(f'{self.owner.url}{TRACKING_ENDPOINT}/{self.id}/frame',
                                      json={'image_jpeg': image, 'frame_index': index},
                                      timeout=min(20, self.owner.timeout))
            result = self.owner._tracking_response(response, rgb.shape, digest, index)
            if result['session_id'] != self.id or not isinstance(result['objects'], list):
                raise ValueError('Tracking session or object list does not match')
            tracked = {}
            for item in result['objects']:
                object_id = item['id']
                if object_id not in self.ids or object_id in tracked:
                    raise ValueError('Tracker returned an unknown or duplicate object id')
                mask, _ = decode_png(item['mask_png'], mask=True)
                score = item['score']
                if (mask.shape != self.shape[:2] or not mask.any()
                        or isinstance(score, bool) or not isinstance(score, (float, int))
                        or not 0 <= score <= 1):
                    raise ValueError('Tracking mask or presence score is invalid')
                tracked[object_id] = {'mask': mask, 'score': float(score)}
        except (ToolError, httpx.HTTPError, ValueError, KeyError, TypeError, OSError) as exc:
            # The server may already have consumed this input; never retry it into
            # the same temporal state after a lost or invalid response.
            self.close()
            raise ToolError(f'SAM3.1 tracking frame {index} failed: {exc}') from exc
        self.frame_index = index
        return tracked

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                self.http.delete(f'{self.owner.url}{TRACKING_ENDPOINT}/{self.id}', timeout=2)
            except httpx.HTTPError:
                pass  # The service will expire the abandoned session.
            finally:
                self.http.close()


class Sam31Client(SegmentationClient):
    tool_name = 'SAM3.1'
    expected_model = (MODEL_ID, MODEL_REVISION)

    def __init__(self, url=None, **kwargs):
        super().__init__(url or os.environ.get('CAP_SAM31_URL')
                         or os.environ.get('CAP_SAM3_URL') or DEFAULT_URL, **kwargs)

    def segment(self, rgb, description, *, min_score=0.3):
        result = super().segment(rgb, validate_description(description), min_score=min_score)
        if result.get('prompt_type') != 'text' or result.get('input_description') != description:
            raise ToolError('SAM3.1 text prompt identity does not match the service response')
        return result

    def start_tracking(self, rgb, masks):
        rgb = validate_rgb(rgb)
        if not isinstance(masks, dict) or not masks or len(masks) > 16:
            raise ValueError('SAM3.1 tracking requires 1..16 named seed masks')
        seed_masks = []
        for object_id, mask in masks.items():
            mask = np.asarray(mask)
            if (not isinstance(object_id, str) or not object_id or len(object_id) > 128
                    or mask.dtype != bool or mask.shape != rgb.shape[:2]
                    or np.count_nonzero(mask) < 30):
                raise ValueError('Each seed mask must be a named, aligned boolean mask with at least 30 pixels')
            stream = encode_png(mask.astype(np.uint8) * 255)
            seed_masks.append({'id': object_id, 'mask_png': base64.b64encode(stream).decode('ascii')})
        image, digest = _encoded_rgb(rgb)
        # The seed stays compatible with older services. Ask once for 1-bit video masks.
        request = {'image_jpeg': image, 'seed_masks': seed_masks, 'bilevel_masks': True}
        http = httpx.Client(timeout=self.timeout, transport=self.transport, trust_env=False)
        session = None
        try:
            try:
                response = http.post(self.url + TRACKING_ENDPOINT, json=request)
            except httpx.ConnectError:
                if not self._ensure_service():
                    raise
                response = http.post(self.url + TRACKING_ENDPOINT, json=request)
            result = self._tracking_response(response, rgb.shape, digest, 0)
            session_id = str(UUID(result['session_id']))
            if result['ids'] != list(masks):
                raise ValueError('Tracking session seed ids did not match')
            session = Sam31TrackingSession(self, http, session_id, rgb.shape, masks)
            return session
        except (ToolError, httpx.HTTPError, ValueError, KeyError, TypeError, OSError) as exc:
            raise ToolError(f'SAM3.1 tracking initialization failed: {exc}') from exc
        finally:
            if session is None:
                http.close()

    def _tracking_response(self, response, shape, digest, index):
        if response.is_error:
            raise ToolError(f'SAM3.1 HTTP {response.status_code}: {response.text[:500]}')
        result = response.json()
        if (not isinstance(result, dict) or result.get('schema_version') != 1
                or (result.get('model'), result.get('model_revision')) != self.expected_model
                or result.get('image_size') != list(shape[:2])
                or result.get('image_sha256') != digest or result.get('frame_index') != index):
            raise ValueError('Tracking response model, frame, image or schema does not match')
        return result

    def _ensure_service(self):
        from skillfactory.tools.sam31_lifecycle import ensure_local_service

        return ensure_local_service(self.url, timeout=self.startup_timeout)
