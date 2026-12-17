"""Connect the shared simulator worker to SAM3.1 segmentation and tracking."""
from __future__ import annotations

import time
import uuid
from cap_policy.robotics.capabilities import (
    PolicySkills,
    external_tool_enabled,
    skill_table,
)
from cap_policy.robotics.capabilities import (
    interface_context as original_interface,
)
from cap_policy.runtime import simulation
from cap_policy.runtime.runtime_support import _emit
from skillfactory.compat import bind
from skillfactory.tools.sam31 import Sam31Client, validate_description
from skillfactory.tools.segmentation import validate_box, validate_rgb


def extend_interface(context):
    context['skills'] = skill_table(primitives=context.get('primitives'))
    return context


def interface_context(**kwargs):
    return extend_interface(original_interface(**kwargs))


class ExternalPolicySkills(PolicySkills):
    def start_video_tracking(self, rgb, masks):
        return self._client.start_tracking(rgb, masks)

    def segment_object(self, observation, box_xyxy, *, min_score=0.3):
        rgb = validate_rgb(observation['rgb'])
        box = validate_box(box_xyxy, rgb.shape)
        return self._segment(observation, rgb, box, min_score=min_score, prompt_type='box')

    def segment_object_text(self, observation, description, *, min_score=0.3):
        if not isinstance(observation, dict):
            observation = {'rgb': observation}
        rgb = validate_rgb(observation['rgb'])
        description = validate_description(description)
        return self._segment(observation, rgb, description, min_score=min_score, prompt_type='text')

    def _segment(self, observation, rgb, prompt, *, min_score, prompt_type):
        call_id, started = uuid.uuid4().hex, time.monotonic()
        metadata = {'call_id': call_id, 'skill': ('segment_object' if prompt_type == 'box'
                                               else 'segment_object_text'), 'tool': 'sam31',
                    'camera': dict(observation.get('camera', {})),
                    'prompt_type': prompt_type,
                    'instruction': f'box_xyxy={prompt}' if prompt_type == 'box' else prompt,
                    'min_score': min_score, 'step_id': self._step_id}
        metadata['input_box_xyxy' if prompt_type == 'box' else 'input_description'] = prompt
        if self._event_queue is not None:
            _emit(self._event_queue, 'external_tool_call', 'Calling SAM3.1', phase='perception',
                  data=metadata)
        try:
            method = self._client.segment_box if prompt_type == 'box' else self._client.segment
            result = method(rgb, prompt, min_score=min_score)
        except Exception as exc:
            if self._event_queue is not None:
                _emit(self._event_queue, 'external_tool_error', 'SAM3.1 call failed',
                      phase='perception', data={**metadata,
                                               'elapsed_seconds': time.monotonic() - started,
                                               'error': str(exc)[:1000]})
            raise
        elapsed = time.monotonic() - started
        result['camera'] = dict(observation.get('camera', {}))
        evidence = {'instances': [{k: v for k, v in item.items() if k != 'mask'}
                                  for item in result['instances']]}
        if self._evidence_dir is not None and self._event_queue is not None:
            from skillfactory.tools.evidence import save_segmentation_evidence
            try:
                evidence = save_segmentation_evidence(
                    self._evidence_dir, call_id, observation, result['instances'])
            except OSError as exc:
                evidence['evidence_error'] = str(exc)[:500]
        if self._event_queue is not None:
            _emit(self._event_queue, 'skill', 'SAM3.1 returned instance masks', phase='perception',
                  data={**metadata, 'tool': result['model'],
                        'elapsed_seconds': elapsed,
                        'image_size': result['image_size'], 'text': result['text'],
                        'model_revision': result['model_revision'], 'camera': result['camera'],
                        'image_sha256': result['image_sha256'],
                        **evidence})
        return result

    def __init__(self, *, event_queue=None, evidence_dir=None, step_id=None):
        super().__init__(event_queue=event_queue)
        self._client = Sam31Client()
        self._event_queue = event_queue
        self._evidence_dir = evidence_dir
        self._step_id = step_id


def policy_skills_factory():
    return ExternalPolicySkills if external_tool_enabled('sam3') else PolicySkills


def tool_worker(config, run_dir, event_queue, stop_event):
    namespace = dict(vars(simulation))
    for name, function in vars(simulation).items():
        if callable(function) and getattr(function, '__module__', None) == simulation.__name__:
            namespace[name] = bind(function, namespace=namespace)
    namespace['PolicySkills'] = policy_skills_factory()
    namespace['worker_main'](config, run_dir, event_queue, stop_event)
