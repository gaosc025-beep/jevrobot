"""Official SAM3 text grounding and interactive predictor; no InstructSAM."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from cap_policy import PROJECT_ROOT
from skillfactory.tools.segmentation import validate_box, validate_rgb
from skillfactory.tools.sam3 import (
    MODEL_ID, MODEL_REVISION, SOURCE_REVISION, validate_description,
)

SAM3_ROOT = PROJECT_ROOT / 'external_tools/SAM3'
SOURCE_DIR = SAM3_ROOT / 'source'
MODEL_DIR = SAM3_ROOT / 'model'
CHECKPOINT = MODEL_DIR / 'sam3.pt'
PYTHON = SAM3_ROOT / '.venv/bin/python'


def text_instances(masks, scores, description, image_shape, min_score):
    masks, scores = np.asarray(masks), np.asarray(scores)
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if (masks.ndim != 3 or masks.shape[1:] != tuple(image_shape[:2])
            or scores.shape != (len(masks),) or not np.isfinite(masks).all()
            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))):
        raise RuntimeError('Unexpected SAM3 text prediction tensors or image alignment')
    instances = []
    for slot in np.argsort(-scores):
        if scores[slot] < min_score:
            continue
        mask = masks[slot] > 0
        rows, cols = np.nonzero(mask)
        if not rows.size:
            continue
        instances.append({
            'name': description, 'score': float(scores[slot]), 'mask': mask,
            'box_xyxy': [int(cols.min()), int(rows.min()),
                         int(cols.max()) + 1, int(rows.max()) + 1],
            'area': int(rows.size), 'object_id': len(instances), 'slot': int(slot),
        })
    return instances


def select_box_instance(masks, scores, box_xyxy, min_score):
    """Select the highest-quality nonempty interactive prediction overlapping the box."""
    masks, scores = np.asarray(masks), np.asarray(scores)
    if (masks.ndim != 3 or scores.shape != (len(masks),)
            or not np.isfinite(masks).all() or not np.isfinite(scores).all()):
        raise RuntimeError('Unexpected SAM3 interactive prediction tensors')
    x0, y0, x1, y1 = box_xyxy
    for slot in np.argsort(-scores):
        # The interactive decoder estimates IoU, not an object identity probability.
        score = float(np.clip(scores[slot], 0, 1))
        if score < min_score:
            continue
        mask = masks[slot] > 0
        rows, cols = np.nonzero(mask)
        if not rows.size:
            continue
        bounds = [int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1]
        left, top, right, bottom = bounds
        if min(x1, right) <= max(x0, left) or min(y1, bottom) <= max(y0, top):
            continue
        return [{'name': 'box_target', 'score': score, 'mask': mask,
                 'box_xyxy': bounds, 'area': int(rows.size), 'object_id': 0,
                 'slot': int(slot)}]
    return []


class Sam3Backend:
    def __init__(self, *, checkpoint=CHECKPOINT, source_dir=SOURCE_DIR, device='cuda:0'):
        import torch

        checkpoint, source_dir = Path(checkpoint), Path(source_dir)
        manifest = json.loads((checkpoint.parent / 'deployment.json').read_text())
        if (manifest.get('model'), manifest.get('model_revision'),
                manifest.get('source_revision')) != (MODEL_ID, MODEL_REVISION, SOURCE_REVISION):
            raise RuntimeError('SAM3 deployment manifest does not match the pinned model/source')
        if device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable in the standalone SAM3 environment')
        sys.path.insert(0, str(source_dir.resolve()))
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        # Upstream's loader ignores missing keys. Load explicitly so missing tracker
        # weights cannot silently leave an untrained interactive decoder in service.
        self.model = build_sam3_image_model(
            device='cpu', load_from_HF=False, enable_inst_interactivity=True)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if 'model' in state and isinstance(state['model'], dict):
            state = state['model']
        converted = {key.removeprefix('detector.'): value for key, value in state.items()
                     if key.startswith('detector.')}
        converted.update({'inst_interactive_predictor.model.' + key.removeprefix('tracker.'): value
                          for key, value in state.items() if key.startswith('tracker.')})
        info = self.model.load_state_dict(converted, strict=False)
        if info.missing_keys:
            raise RuntimeError(f'SAM3 checkpoint is incomplete: {info.missing_keys}')
        del state, converted
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.processor = Sam3Processor(self.model, device=str(self.device))
        self._encoded_image = None

    def _image_state(self, rgb):
        from PIL import Image

        cached = self._encoded_image
        if cached is None or not np.array_equal(rgb, cached[0]):
            cached = None
            self._encoded_image = None
            state = self.processor.set_image(Image.fromarray(rgb))
            self._encoded_image = (rgb.copy(), state)
        else:
            _, state = cached
        # The pinned text decoder writes prompt features into backbone_out and
        # masks/scores into state. Share only the read-only image tensors.
        return {**state, 'backbone_out': state['backbone_out'].copy()}

    def segment(self, rgb, description, *, min_score=0.3):
        import torch

        rgb = validate_rgb(rgb)
        description = validate_description(description)
        with torch.inference_mode(), torch.autocast(
                device_type=self.device.type, dtype=torch.bfloat16,
                enabled=self.device.type == 'cuda'):
            # Set on every request: the processor retains this threshold across calls.
            self.processor.set_confidence_threshold(min_score)
            state = self._image_state(rgb)
            output = self.processor.set_text_prompt(prompt=description, state=state)
            masks = output['masks'].detach().cpu().numpy()
            scores = output['scores'].float().detach().cpu().numpy()
        return {'text': description, 'instances': text_instances(
            masks, scores, description, rgb.shape, min_score)}

    def segment_box(self, rgb, box_xyxy, *, min_score=0.3):
        import torch

        rgb = validate_rgb(rgb)
        box = validate_box(box_xyxy, rgb.shape)
        with torch.inference_mode(), torch.autocast(
                device_type=self.device.type, dtype=torch.bfloat16,
                enabled=self.device.type == 'cuda'):
            state = self._image_state(rgb)
            masks, scores, _ = self.model.predict_inst(
                state, box=np.asarray(box, dtype=np.float32),
                multimask_output=True, return_logits=False, normalize_coords=True)
        if np.asarray(masks).shape[1:] != rgb.shape[:2]:
            raise RuntimeError('SAM3 masks do not align with the original RGB')
        return {'text': '', 'instances': select_box_instance(masks, scores, box, min_score)}
