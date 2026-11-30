"""Loopback HTTP service, with one resident model and serialized GPU inference."""
from __future__ import annotations

import base64
import hashlib
import threading
import time
from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from skillfactory.tools.sam3 import MODEL_ID, MODEL_REVISION
from skillfactory.tools.segmentation import MAX_IMAGE_BYTES, decode_image, encode_png, validate_box


class SegmentRequest(BaseModel):
    image_jpeg: str = Field(max_length=MAX_IMAGE_BYTES * 4 // 3 + 4)
    instruction: str = Field(min_length=1, max_length=4096)
    min_score: float = Field(default=0.3, ge=0, le=1, allow_inf_nan=False)


class BoxSegmentRequest(BaseModel):
    image_jpeg: str = Field(max_length=MAX_IMAGE_BYTES * 4 // 3 + 4)
    box_xyxy: list[Annotated[float, Field(strict=True, allow_inf_nan=False)]] = Field(
        min_length=4, max_length=4, strict=True)
    min_score: float = Field(default=0.3, ge=0, le=1, allow_inf_nan=False)


def create_app(*, backend_factory, model_id=MODEL_ID,
               model_revision=MODEL_REVISION, language_endpoint=True, warmup=False):
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        if app.state.backend is None:
            app.state.backend = backend_factory()
        if warmup:
            app.state.backend.segment_box(np.zeros((512, 512, 3), dtype=np.uint8),
                                          [128, 128, 384, 384], min_score=1.0)
        yield

    app = FastAPI(title=f'{model_id} external tool', lifespan=lifespan)
    app.state.backend = None

    @app.get('/health')
    def health():
        return {'ready': app.state.backend is not None, 'model': model_id,
                'model_revision': model_revision, 'schema_version': 1,
                'text_prompt_available': language_endpoint and hasattr(app.state.backend, 'segment'),
                'box_prompt_available': hasattr(app.state.backend, 'segment_box')}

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
            raise HTTPException(422, 'This backend has no supported box prompting API; use SAM3')
        started = time.monotonic()
        try:
            with lock:
                result = app.state.backend.segment_box(rgb, box, min_score=request.min_score)
            instances = [{**{key: value for key, value in item.items() if key != 'mask'},
                          'mask_png': base64.b64encode(encode_png(
                              item['mask'].astype(np.uint8) * 255)).decode('ascii')}
                         for item in result['instances']]
        except Exception as exc:
            import logging
            logging.getLogger(__name__).exception('SAM3 box inference failed')
            raise HTTPException(503, 'Box inference failed; inspect the server log') from exc
        return {'schema_version': 1, 'model': model_id, 'model_revision': model_revision,
                'image_sha256': hashlib.sha256(raw).hexdigest(), 'image_size': list(rgb.shape[:2]),
                'prompt_type': 'box', 'input_box_xyxy': box,
                'text': '', 'instances': instances,
                'elapsed_seconds': time.monotonic() - started}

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
                          'mask_png': base64.b64encode(encode_png(
                              item['mask'].astype(np.uint8) * 255)).decode('ascii')}
                         for item in result['instances']]
        except Exception as exc:
            import logging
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
