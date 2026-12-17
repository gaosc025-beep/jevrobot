"""SAM 3.1 image prompts and incremental, mask-prompted video tracking."""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cap_policy import PROJECT_ROOT
from skillfactory.tools.sam31 import MODEL_ID, MODEL_REVISION, SOURCE_REVISION
from skillfactory.tools.segmentation import validate_box, validate_rgb

SAM31_ROOT = PROJECT_ROOT / 'external_tools/SAM3.1'
SOURCE_DIR = SAM31_ROOT / 'source'
MODEL_DIR = SAM31_ROOT / 'model'
CHECKPOINT = MODEL_DIR / 'sam3.1_multiplex.pt'
PYTHON = SAM31_ROOT / '.venv/bin/python'


def text_instances(masks, scores, description, image_shape, min_score):
    masks, scores = np.asarray(masks), np.asarray(scores)
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if (masks.ndim != 3 or masks.shape[1:] != tuple(image_shape[:2])
            or scores.shape != (len(masks),) or not np.isfinite(masks).all()
            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))):
        raise RuntimeError('Unexpected SAM3.1 text prediction tensors or image alignment')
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
        raise RuntimeError('Unexpected SAM3.1 interactive prediction tensors')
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


@dataclass
class VideoState:
    shape: tuple
    groups: list


def _mask_groups(masks):
    # Objects in one multiplex bucket compete for pixels in the memory encoder.
    # Preserve intentionally overlapping registrations (e.g. handle and body).
    groups = []
    for name, mask in masks.items():
        for occupied, group in groups:
            if not np.any(occupied & mask):
                occupied |= mask
                group[name] = mask
                break
        else:
            groups.append((mask.copy(), {name: mask}))
    return [group for _, group in groups]


class Sam31Backend:
    def __init__(self, *, checkpoint=CHECKPOINT, source_dir=SOURCE_DIR, device='cuda:0'):
        import torch

        checkpoint, source_dir = Path(checkpoint), Path(source_dir)
        manifest = json.loads((checkpoint.parent / 'deployment.json').read_text())
        identity = (manifest.get('model'), manifest.get('model_revision'),
                    manifest.get('source_revision'))
        if identity != (MODEL_ID, MODEL_REVISION, SOURCE_REVISION):
            raise RuntimeError('SAM3.1 deployment manifest does not match its pinned model and source')
        if not device.startswith('cuda') or not torch.cuda.is_available():
            raise RuntimeError('SAM3.1 multiplex video inference requires an available CUDA GPU')
        self.torch = torch
        self.device = torch.device(device)
        # Upstream tracker state uses the current CUDA device for tensor creation.
        torch.cuda.set_device(self.device)
        sys.path.insert(0, str(source_dir.resolve()))
        from sam3 import model_builder as upstream
        from sam3.model.data_misc import NestedTensor
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model.sam3_multiplex_detector import Sam3MultiplexDetector
        from torchvision.transforms.v2.functional import to_image

        self.nested_tensor = NestedTensor
        self.to_image = to_image
        # Match the pinned upstream video builder. Load the merged checkpoint once,
        # and share its image backbone between detection and mask propagation.
        tracker = upstream.build_sam3_multiplex_video_model(load_from_HF=False, device='cpu')
        tracker.backbone = None
        backbone = upstream.SAM3VLBackboneTri(
            scalp=0, visual=upstream._create_multiplex_tri_backbone(),
            text=upstream._create_text_encoder(
                str(source_dir / 'sam3/assets/bpe_simple_vocab_16e6.txt.gz')))
        detector = Sam3MultiplexDetector(
            num_feature_levels=1, backbone=backbone,
            transformer=upstream._create_sam3_transformer(use_fa3=False),
            segmentation_head=upstream._create_segmentation_head(use_fa3=False),
            semantic_segmentation_head=None,
            input_geometry_encoder=upstream._create_geometry_encoder(),
            use_early_fusion=True, use_dot_prod_scoring=True,
            dot_prod_scoring=upstream._create_dot_product_scoring(),
            supervise_joint_box_scores=True, is_multiplex=True)
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
        weights = weights.get('model', weights)
        for module, prefix in ((tracker, 'tracker.model.'), (detector, 'detector.')):
            module.load_state_dict({key.removeprefix(prefix): value for key, value in weights.items()
                                    if key.startswith(prefix)}, strict=True)
        tracker.backbone = backbone
        self.tracker = tracker.to(self.device).eval()
        self.detector = detector.to(self.device).eval()
        self.processor = Sam3Processor(detector, resolution=tracker.image_size, device=self.device)
        self.history_length = max(tracker.max_obj_ptrs_in_encoder,
                                  tracker.num_maskmem * tracker.memory_temporal_stride_for_eval)

    def _encode(self, rgb):
        return self.processor.transform(self.to_image(rgb).to(self.device)).unsqueeze(0)

    def _inference(self):
        return self.torch.autocast('cuda', dtype=self.torch.bfloat16)

    def segment(self, rgb, description, *, min_score=0.3):
        rgb = validate_rgb(rgb)
        height, width = rgb.shape[:2]
        with self.torch.cuda.device(self.device), self.torch.inference_mode(), self._inference():
            features = self.detector.backbone.forward_image(
                self.nested_tensor(self._encode(rgb), None),
                need_interactive_out=False, need_propagation_out=False)
            self.processor.confidence_threshold = min_score
            output = self.processor.set_text_prompt(description, {
                'original_height': height, 'original_width': width, 'backbone_out': features})
        return {'text': description, 'instances': text_instances(
            output['masks'].cpu().numpy(), output['scores'].float().cpu().numpy(),
            description, rgb.shape, min_score)}

    def segment_box(self, rgb, box_xyxy, *, min_score=0.3):
        rgb = validate_rgb(rgb)
        box = validate_box(box_xyxy, rgb.shape)
        height, width = rgb.shape[:2]
        with self.torch.cuda.device(self.device), self.torch.inference_mode(), self._inference():
            features = self.tracker.forward_image(self.nested_tensor(self._encode(rgb), None),
                                                  need_interactive_out=True)['interactive']
            prompt_encoder = self.tracker.interactive_sam_prompt_encoder
            decoder = self.tracker.interactive_sam_mask_decoder
            prompt = self.torch.tensor([box], device=self.device) * self.torch.tensor(
                [self.tracker.image_size / width, self.tracker.image_size / height] * 2,
                device=self.device)
            sparse, dense = prompt_encoder(points=None, boxes=prompt, masks=None)
            fpn = [feature.tensors for feature in features['backbone_fpn']]
            masks, ious, _, _ = decoder(
                image_embeddings=fpn[-1] + self.tracker.interactivity_no_mem_embed.reshape(1, -1, 1, 1),
                image_pe=prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense, multimask_output=True, repeat_image=True,
                high_res_features=fpn[:-1])
            masks = self.torch.nn.functional.interpolate(
                masks.float(), (height, width), mode='bilinear', align_corners=False)[0]
        return {'text': '', 'instances': select_box_instance(
            masks.cpu().numpy(), ious[0].float().cpu().numpy(), box, min_score)}

    def _tracking_features(self, rgb):
        image = self._encode(rgb)
        features = self.tracker.forward_image(self.nested_tensor(image, None),
                                              need_interactive_out=True,
                                              need_propagation_out=True)
        return image, features

    def start_tracking(self, rgb, masks):
        rgb = validate_rgb(rgb)
        height, width = rgb.shape[:2]
        groups = []
        with self.torch.cuda.device(self.device), self.torch.inference_mode(), self._inference():
            features = self._tracking_features(rgb)
            for group in _mask_groups(masks):
                state = self.tracker.init_state(height, width, 1, cached_features={0: features})
                names = dict(enumerate(group))
                self.tracker.add_new_masks(
                    state, frame_idx=0, obj_ids=list(names),
                    masks=self.torch.from_numpy(np.stack(tuple(group.values()))),
                    add_mask_to_memory=True)
                self.tracker.propagate_in_video_preflight(state, run_mem_encoder=True)
                state['cached_features'].clear()
                groups.append((names, state))
        return VideoState(rgb.shape, groups)

    def update_tracking(self, video, frame_index, rgb):
        rgb = validate_rgb(rgb)
        if rgb.shape != video.shape:
            raise ValueError('Tracking frame dimensions changed')
        objects = {}
        with self.torch.cuda.device(self.device), self.torch.inference_mode(), self._inference():
            features = self._tracking_features(rgb)
            for names, state in video.groups:
                state['num_frames'] = frame_index + 1
                state['cached_features'][frame_index] = features
                stream = self.tracker.propagate_in_video(
                    state, start_frame_idx=frame_index, max_frame_num_to_track=0,
                    reverse=False, tqdm_disable=True, run_mem_encoder=True)
                try:
                    index, ids, _, logits, presence = next(stream)
                finally:
                    stream.close()
                    state['cached_features'].clear()
                if index != frame_index or list(ids) != list(names):
                    raise RuntimeError('SAM3.1 returned an unexpected frame or object id')
                masks = (logits[:, 0] > 0).cpu().numpy()
                scores = presence.reshape(-1).float().sigmoid().cpu().numpy()
                if masks.shape != (len(ids), *rgb.shape[:2]) or scores.shape != (len(ids),):
                    raise RuntimeError('SAM3.1 returned invalid tracking dimensions')
                for obj_id, mask, score in zip(ids, masks, scores, strict=True):
                    if score >= .5 and mask.any():
                        objects[names[obj_id]] = {'mask': mask, 'score': float(score)}
                self._trim_history(state, frame_index)
        return objects

    def _trim_history(self, state, index):
        # Retain prompts (conditioning memory) and only the non-conditioning
        # frames that upcoming attention can use. No decoded frame history is retained.
        expired = index - self.history_length
        if expired <= 0:
            return
        state['output_dict']['non_cond_frame_outputs'].pop(expired, None)
        state['frames_already_tracked'].pop(expired, None)
        for output in state['output_dict_per_obj'].values():
            output['non_cond_frame_outputs'].pop(expired, None)
