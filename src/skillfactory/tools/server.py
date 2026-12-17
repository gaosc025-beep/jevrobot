"""Loopback HTTP service, with one resident model and serialized GPU inference."""
from __future__ import annotations

import base64
import hashlib
import logging
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated
from uuid import UUID, uuid4

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from skillfactory.tools.sam31 import MODEL_ID, MODEL_REVISION
from skillfactory.tools.segmentation import (
    MAX_IMAGE_BYTES,
    decode_image,
    decode_png,
    encode_png,
    validate_box,
)


class SegmentRequest(BaseModel):
    image_jpeg: str = Field(max_length=MAX_IMAGE_BYTES * 4 // 3 + 4)
    instruction: str = Field(min_length=1, max_length=4096)
    min_score: float = Field(default=0.3, ge=0, le=1, allow_inf_nan=False)


class BoxSegmentRequest(BaseModel):
    image_jpeg: str = Field(max_length=MAX_IMAGE_BYTES * 4 // 3 + 4)
    box_xyxy: list[Annotated[float, Field(strict=True, allow_inf_nan=False)]] = Field(
        min_length=4, max_length=4, strict=True)
    min_score: float = Field(default=0.3, ge=0, le=1, allow_inf_nan=False)


class SeedMaskRequest(BaseModel):
    id: str = Field(min_length=1, max_length=128)
    mask_png: str = Field(max_length=MAX_IMAGE_BYTES * 4 // 3 + 4)


class StartTrackingRequest(BaseModel):
    image_jpeg: str = Field(max_length=MAX_IMAGE_BYTES * 4 // 3 + 4)
    seed_masks: list[SeedMaskRequest] = Field(min_length=1, max_length=16)
    bilevel_masks: bool = False


class TrackingFrameRequest(BaseModel):
    image_jpeg: str = Field(max_length=MAX_IMAGE_BYTES * 4 // 3 + 4)
    frame_index: int = Field(ge=1, strict=True)


@dataclass
class TrackingSession:
    state: object
    shape: tuple
    frame_index: int
    last_use: float
    bilevel_masks: bool


def _encoded_mask(mask, *, bilevel=False):
    pixels = np.asarray(mask, dtype=bool) if bilevel else mask.astype(np.uint8) * 255
    return base64.b64encode(encode_png(pixels)).decode('ascii')


def create_app(*, backend_factory, model_id=MODEL_ID,
               model_revision=MODEL_REVISION, language_endpoint=True, warmup=False,
               tracking_idle_seconds=900, max_tracking_sessions=8):
    lock = threading.Lock()
    sessions = {}

    def expire_sessions():
        cutoff = time.monotonic() - tracking_idle_seconds
        for session_id in [key for key, session in sessions.items() if session.last_use < cutoff]:
            del sessions[session_id]

    def tracking_backend():
        backend = app.state.backend
        if backend is None:
            raise HTTPException(503, 'Model is not ready')
        if not hasattr(backend, 'start_tracking') or not hasattr(backend, 'update_tracking'):
            raise HTTPException(422, 'This backend has no SAM3.1 video tracking API')
        return backend

    def tracking_metadata(rgb, raw, session_id, frame_index, started):
        return {'schema_version': 1, 'model': model_id, 'model_revision': model_revision,
                'image_sha256': hashlib.sha256(raw).hexdigest(), 'image_size': list(rgb.shape[:2]),
                'session_id': str(session_id), 'frame_index': frame_index,
                'elapsed_seconds': time.monotonic() - started}

    @asynccontextmanager
    async def lifespan(app):
        if app.state.backend is None:
            app.state.backend = backend_factory()
        if warmup:
            app.state.backend.segment_box(np.zeros((512, 512, 3), dtype=np.uint8),
                                          [128, 128, 384, 384], min_score=1.0)
        try:
            yield
        finally:
            sessions.clear()

    app = FastAPI(title=f'{model_id} external tool', lifespan=lifespan)
    app.state.backend = None

    @app.get('/health')
    def health():
        return {'ready': app.state.backend is not None, 'model': model_id,
                'model_revision': model_revision, 'schema_version': 1,
                'text_prompt_available': language_endpoint and hasattr(app.state.backend, 'segment'),
                'box_prompt_available': hasattr(app.state.backend, 'segment_box'),
                'video_tracking_available': (hasattr(app.state.backend, 'start_tracking')
                                             and hasattr(app.state.backend, 'update_tracking'))}

    @app.post('/v1/segment/box')
    def segment_box(request: BoxSegmentRequest):
        try:
            rgb, raw = decode_image(request.image_jpeg)
            box = validate_box(request.box_xyxy, rgb.shape)
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc
        if app.state.backend is None:
            raise HTTPException(503, 'Model is not ready')
        if not hasattr(app.state.backend, 'segment_box'):
            raise HTTPException(422, 'This backend has no supported box prompting API')
        started = time.monotonic()
        try:
            with lock:
                result = app.state.backend.segment_box(rgb, box, min_score=request.min_score)
            instances = [{**{key: value for key, value in item.items() if key != 'mask'},
                          'mask_png': _encoded_mask(item['mask'])}
                         for item in result['instances']]
        except Exception as exc:
            logging.getLogger(__name__).exception('Box segmentation inference failed')
            raise HTTPException(503, 'Box inference failed; inspect the server log') from exc
        return {'schema_version': 1, 'model': model_id, 'model_revision': model_revision,
                'image_sha256': hashlib.sha256(raw).hexdigest(), 'image_size': list(rgb.shape[:2]),
                'prompt_type': 'box', 'input_box_xyxy': box,
                'text': '', 'instances': instances,
                'elapsed_seconds': time.monotonic() - started}

    @app.post('/v1/tracking/sessions', status_code=201)
    def start_tracking(request: StartTrackingRequest):
        try:
            rgb, raw = decode_image(request.image_jpeg)
            masks = {}
            for item in request.seed_masks:
                mask, _ = decode_png(item.mask_png, mask=True)
                if mask.shape != rgb.shape[:2] or item.id in masks:
                    raise ValueError('Seed masks must have unique ids and align with the initial frame')
                if np.count_nonzero(mask) < 30:
                    raise ValueError('Every seed mask must contain at least 30 pixels')
                masks[item.id] = mask
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc
        backend = tracking_backend()
        started = time.monotonic()
        session_id = uuid4()
        with lock:
            expire_sessions()
            if len(sessions) >= max_tracking_sessions:
                raise HTTPException(503, 'All video tracking sessions are in use')
            try:
                state = backend.start_tracking(rgb, masks)
            except Exception as exc:
                logging.getLogger(__name__).exception('SAM3.1 tracking initialization failed')
                raise HTTPException(503, 'Video tracking initialization failed; inspect server log') from exc
            sessions[session_id] = TrackingSession(state, rgb.shape, 0, time.monotonic(), request.bilevel_masks)
        return {**tracking_metadata(rgb, raw, session_id, 0, started), 'ids': list(masks)}

    @app.post('/v1/tracking/sessions/{session_id}/frame')
    def update_tracking(session_id: UUID, request: TrackingFrameRequest):
        try:
            rgb, raw = decode_image(request.image_jpeg)
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc
        backend = tracking_backend()
        started = time.monotonic()
        with lock:
            expire_sessions()
            session = sessions.get(session_id)
            if session is None:
                raise HTTPException(404, 'Tracking session closed or expired')
            if request.frame_index != session.frame_index + 1:
                raise HTTPException(409, 'Tracking frames must arrive in consecutive order')
            if rgb.shape != session.shape:
                raise HTTPException(422, 'Tracking frame dimensions changed')
            try:
                tracked = backend.update_tracking(session.state, request.frame_index, rgb)
                objects = [{'id': object_id, 'score': float(item['score']),
                            'mask_png': _encoded_mask(item['mask'], bilevel=session.bilevel_masks)}
                           for object_id, item in tracked.items()]
            except Exception as exc:
                del sessions[session_id]
                logging.getLogger(__name__).exception('SAM3.1 video tracking failed')
                raise HTTPException(503, 'Video tracking failed; the session was closed') from exc
            session.frame_index = request.frame_index
            session.last_use = time.monotonic()
        return {**tracking_metadata(rgb, raw, session_id, request.frame_index, started),
                'objects': objects}

    @app.delete('/v1/tracking/sessions/{session_id}', status_code=204)
    def close_tracking(session_id: UUID):
        with lock:
            sessions.pop(session_id, None)

    def segment(request: SegmentRequest):
        try:
            rgb, raw = decode_image(request.image_jpeg)
            if not request.instruction.strip():
                raise ValueError('Instruction must not be blank')
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc
        if app.state.backend is None:
            raise HTTPException(503, 'Model is not ready')
        if not hasattr(app.state.backend, 'segment'):
            raise HTTPException(422, 'This backend has no text prompting API')
        started = time.monotonic()
        try:
            with lock:
                result = app.state.backend.segment(rgb, request.instruction,
                                                   min_score=request.min_score)
            instances = [{**{key: value for key, value in item.items() if key != 'mask'},
                          'mask_png': _encoded_mask(item['mask'])}
                         for item in result['instances']]
        except Exception as exc:
            logging.getLogger(__name__).exception('Text segmentation inference failed')
            raise HTTPException(503, 'Inference failed; inspect the server log') from exc
        return {'schema_version': 1, 'model': model_id, 'model_revision': model_revision,
                'image_sha256': hashlib.sha256(raw).hexdigest(), 'image_size': list(rgb.shape[:2]),
                'prompt_type': 'text', 'input_description': request.instruction,
                'text': result['text'], 'instances': instances,
                'elapsed_seconds': time.monotonic() - started}

    if language_endpoint:
        app.post('/v1/segment')(segment)
    return app
