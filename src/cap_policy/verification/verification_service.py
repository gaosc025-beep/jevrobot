"""Parent-owned Verifier: sensor-only evidence, durable reports and cancellation.

The physical worker waits for the report. Model credentials remain in the parent,
never in the worker configuration, generated program or persisted artifacts.
"""
from __future__ import annotations

import asyncio
import copy
import fcntl
import hashlib
import json
import math
import re
import shutil
import time
import uuid
from collections import OrderedDict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from cap_policy.agents.agent_client import AgentError, RelayClient, load_config
from cap_policy.agents.model_records import ModelIO
from cap_policy.agents.prompts import PROMPTS, contains_cjk
from cap_policy.coding.object_appearances import appearance_dataset
from cap_policy.robotics.capabilities import verification_robot_description
from cap_policy.verification.verification_schema import (
    parse_verifier_json,
    specification_output_format,
)
from cap_policy.verification.verifier import (
    VerifierPlugin,
    compact_review_context,
    prepare_model_input,
    sensor_readings,
)
from cap_policy.verification.verifier_output import verification_timeout_seconds

_STATE_LENGTHS = {'joint_positions': 7, 'joint_velocities': 7, 'gripper_positions': 2,
                  'gripper_velocities': 2, 'eef_position': 3, 'eef_quaternion_xyzw': 4}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_report(path, value):
    """Serialize report replacement with the worker's irrevocable gate decision."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = (path.parent / 'report.lock').open('a+') if path.name == 'report.json' else None
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        if lock is not None:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if path.exists():
                previous = json.loads(path.read_text())
                if previous.get('finalized_by_worker'):
                    return False
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
        temporary.replace(path)
        return True
    finally:
        temporary.unlink(missing_ok=True)
        if lock is not None:
            lock.close()


def artifact(root, reference, *, prefix, suffix):
    if not isinstance(reference, str) or not reference.startswith(prefix) or not reference.endswith(suffix):
        raise ValueError('Evidence reference is outside the sensor evidence boundary.')
    root = root.resolve()
    allowed = root / prefix
    path = (root / reference).resolve()
    if (root not in allowed.parents or '..' in Path(reference).parts
            or allowed not in path.parents or not path.is_file()):
        raise ValueError('Evidence artifact is missing or escapes this run.')
    if path.stat().st_size > 4_000_000:
        raise ValueError('Evidence artifact exceeds the size limit.')
    return path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project_state(value):
    state = {}
    for key, length in _STATE_LENGTHS.items():
        numbers = value.get(key)
        if not isinstance(numbers, list) or len(numbers) != length or any(
            type(number) not in (int, float) or not math.isfinite(number) for number in numbers
        ):
            raise ValueError('Invalid proprioceptive sensor evidence: ' + key)
        state[key] = numbers
    for key in ('gripper_command', 'robot_state_source', 'coordinate_frame'):
        if isinstance(value.get(key), str) and not contains_cjk(value[key]):
            state[key] = value[key]
    control_steps = value.get('control_steps')
    if type(control_steps) is not int or control_steps < 0:
        raise ValueError('Snapshot requires a nonnegative sensor tick.')
    return {'robot_state': state, 'control_steps': control_steps}


def action_trace(events, step_id):
    """Never forward the whole event log: evaluation/manifest fields are excluded."""
    active, result, location = False, [], {}
    for event in events:
        data = event.get('data') or {}
        if event.get('type') == 'subtask_start':
            active = data.get('step_id') == step_id
            result = [] if active else result
            location = {}
        if active and event.get('type') == 'code_line':
            location = {k: data[k] for k in ('program_line', 'source_line')
                        if type(data.get(k)) is int and data[k] > 0}
        if not active or event.get('type') not in {'primitive_start', 'primitive_end', 'skill', 'perception', 'motion_progress', 'motion_stalled'}:
            continue
        selected = {key: data[key] for key in ('name', 'status', 'skill', 'perception_status')
                    if isinstance(data.get(key), str) and not contains_cjk(data[key])}
        perception = data.get('perception')
        if event['type'] == 'perception' and isinstance(perception, dict):
            values = {}
            for key in ('position', 'table_height', 'top_height', 'estimated_height', 'confidence'):
                value = perception.get(key)
                numbers = value if isinstance(value, list) else [value]
                if numbers and all(type(v) in (int, float) and math.isfinite(v) for v in numbers):
                    values[key] = value
            selected['perception'] = values
        selected.update(location)
        for key in ('target', 'position', 'eef_position', 'distance_m', 'tolerance_m'):
            value = data.get(key)
            values = value if isinstance(value, list) else [value]
            if values and all(type(v) in (int, float) and math.isfinite(v) for v in values):
                selected[key] = value
        readings = sensor_readings(data.get('robot_state', data))
        if any(key in readings for key in _STATE_LENGTHS):
            selected['robot_state'] = readings
        tick = data.get('control_steps')
        if type(tick) is int and tick >= 0:
            selected['control_steps'] = tick
        result.append({'type': event['type'], 'seq': event['seq'], 'data': selected})
    return result[-256:]


def review_trace(events):
    """Keep action boundaries and perception, plus endpoints of each motion interval."""
    selected, motion = [], []

    def flush_motion():
        if motion:
            selected.append(motion[0])
            if len(motion) > 1:
                selected.append(motion[-1])
            motion.clear()

    for event in events:
        if event['type'] == 'motion_progress':
            motion.append(event)
        else:
            flush_motion()
            selected.append(event)
    flush_motion()
    return selected


def verification_failure(reason):
    return {
        'verdict': None, 'status': 'error', 'verification_error': reason,
        'summary': 'Task verification could not be completed. ' + reason,
        'conditions': [], 'diagnosis': [], 'result_validated': False,
        'observations': [],
        'failure': None,
        'uncertainties': [reason],
    }


class VerificationService:
    def __init__(self, *, config_loader=None, client_factory=RelayClient, plugin=None,
                 robot_description_loader=verification_robot_description):
        self.robot_description_loader = robot_description_loader
        self.config_loader = config_loader or (lambda: load_config('verifier'))
        self.client_factory, self.plugin = client_factory, plugin or VerifierPlugin()
        self._specifications = OrderedDict()
        self._specification_lock = Lock()

    def configuration(self):
        try:
            return {'configured': True, **self.config_loader().public(),
                    'plugin_version': self.plugin.version, 'schema_version': 3,
                    'max_model_calls': getattr(self.plugin, 'max_model_calls', 2)}
        except AgentError as exc:
            return {'configured': False, 'enabled': False, 'error': str(exc)}

    def prepare(self):
        config = self.config_loader()
        if not config.enabled:
            raise ValueError('Verifier 已关闭；逐子任务执行需要启用验证。')
        if not config.supports_images:
            raise ValueError('Verifier 需要支持图像的模型以检查执行后的实际场景。')
        return config

    def _input(self, run_path, request, events):
        from PIL import Image

        from cap_policy.robotics.observation import (
            load_wrist_depth,
            load_wrist_image,
            observation_config,
            wrist_supported,
        )

        # Archived environment metadata, never today's platform setting.
        environment_path = run_path / 'environment.json'
        environment = json.loads(environment_path.read_text()) if environment_path.exists() else {}
        obs_config = observation_config(environment.get('observation_config'))
        capabilities = environment.get('camera_capabilities', {})
        enabled = obs_config['wrist_rgb_enabled'] and wrist_supported(capabilities)
        capture_run_id = environment.get('source_run_id', run_path.name)
        evidence, images, snapshots = [], [], {}
        for phase in ('before', 'after'):
            reference = request[phase + '_ref']
            path = artifact(run_path, reference, prefix='observations/', suffix='.json')
            raw = json.loads(path.read_text())
            snapshots[phase] = project_state(raw)
            evidence.append({'id': phase + '-state', 'kind': 'robot_state', 'phase': phase,
                'description': phase.capitalize() + ' encoder and forward-kinematic readings.',
                'artifact_ref': reference, 'sha256': digest(path),
                'control_steps': snapshots[phase]['control_steps'], 'model_visible': True})
            for kind, key in (('rgb', 'rgb_ref'), ('depth', 'depth_preview_ref')):
                image_ref = raw.get('camera', {}).get(key)
                image_path = artifact(run_path, image_ref, prefix='sensors/', suffix='.jpg')
                with Image.open(image_path) as image:
                    width, height = image.size
                    if image.format != 'JPEG' or max(image.size) > 2048:
                        raise ValueError('Sensor evidence must be a bounded JPEG.')
                    image.verify()
                evidence.append({'id': phase + '-' + kind, 'kind': kind, 'phase': phase,
                    'description': phase.capitalize() + (' RGB sensor image.' if kind == 'rgb' else
                        ' depth visualization; display intensities are not metric distances.'),
                    'image_index': len(images), 'artifact_ref': image_ref,
                    'sha256': digest(image_path), 'control_steps': snapshots[phase]['control_steps'],
                    'width': width, 'height': height, 'model_visible': True})
                if enabled:
                    name = raw.get('camera', {}).get('name')
                    if not isinstance(name, str) or not name:
                        raise ValueError('Fixed camera capture is missing its sensor name.')
                    evidence[-1]['camera'] = name
                images.append(image_path.read_bytes())
            payload, wrist = load_wrist_image(run_path, raw, run_id=capture_run_id,
                enabled=obs_config['wrist_rgb_enabled'], supported=wrist_supported(capabilities))
            if obs_config['wrist_rgb_enabled']:
                entry = {'id': phase + '-wrist-rgb', 'kind': 'rgb', 'phase': phase,
                         'camera': 'wrist', 'control_steps': snapshots[phase]['control_steps'],
                         'model_visible': payload is not None, 'available': payload is not None,
                         'status': wrist['status']}
                if payload is not None:
                    entry.update({k: v for k, v in wrist.items() if k != 'camera'})
                    entry['image_index'] = len(images)
                    images.append(payload)
                else:
                    entry['reason'] = wrist.get('reason', 'Wrist RGB is not enabled for this environment.')
                evidence.append(entry)
            depth_payload, wrist_depth = load_wrist_depth(
                run_path, raw, run_id=capture_run_id,
                enabled=obs_config['wrist_rgb_enabled'], supported=wrist_supported(capabilities))
            if obs_config['wrist_rgb_enabled']:
                entry = {'id': phase + '-wrist-depth', 'kind': 'depth', 'phase': phase,
                         'camera': 'wrist', 'control_steps': snapshots[phase]['control_steps'],
                         'description': phase.capitalize() + ' wrist depth visualization; '
                         'display intensities are not metric distances.',
                         'model_visible': depth_payload is not None,
                         'available': depth_payload is not None, 'status': wrist_depth['status']}
                if depth_payload is not None:
                    entry.update({k: v for k, v in wrist_depth.items() if k != 'camera'})
                    entry['image_index'] = len(images)
                    images.append(depth_payload)
                else:
                    entry['reason'] = wrist_depth.get(
                        'reason', 'Wrist depth is not enabled for this environment.')
                evidence.append(entry)
            # Preserve metric depth and fixed calibration for later Repair/review;
            # do not pass arbitrary source dictionaries or evaluator data to the model.
            for key, suffix in (('depth_ref', '.npy'), ('calibration_ref', '.json')):
                ref = raw.get('camera', {}).get(key)
                if ref:
                    file = artifact(run_path, ref, prefix='sensors/', suffix=suffix)
                    evidence.append({'id': phase + ('-depth-metric' if key == 'depth_ref' else '-calibration'),
                        'kind': 'depth' if key == 'depth_ref' else 'robot_state', 'phase': phase,
                        'description': 'Archived sensor artifact; not supplied to the model.',
                        'artifact_ref': ref, 'sha256': digest(file), 'model_visible': False})
        self._add_frames(run_path, request, events, evidence, images,
                         observation_config=obs_config, capabilities=capabilities,
                         capture_run_id=capture_run_id)
        execution = copy.deepcopy(request['execution'])
        execution['events'] = action_trace(events, request['step']['id'])
        relative = 'verification/' + request['request_id'] + '/execution.json'
        write_report(run_path / relative, execution)
        evidence.append({'id': 'execution', 'kind': 'execution', 'phase': 'during',
                         'description': 'Interpreter outcome and allowlisted action/perception trace.',
                         'artifact_ref': relative, 'sha256': digest(run_path / relative), 'model_visible': True})
        # A small number of measured action-boundary states supports causal review.
        states = [e for e in execution['events'] if e['data'].get('robot_state')]
        if len(states) > 6:
            states = [states[round(i * (len(states) - 1) / 5)] for i in range(6)]
        for event in states:
            readings = event['data']['robot_state']
            tick = readings.get('control_steps', event['data'].get('control_steps'))
            if type(tick) is not int:
                continue
            compact = {key: readings[key] for key in (
                'eef_position', 'joint_positions', 'gripper_positions', 'gripper_command',
                'coordinate_frame') if key in readings}
            evidence.append({'id': f"action-state-{event['seq']}", 'kind': 'robot_state',
                'phase': 'during', 'description': 'Measured robot readings at a recorded action boundary.',
                'control_steps': tick, 'readings': compact, 'artifact_ref': relative,
                'sha256': digest(run_path / relative), 'model_visible': True})
        model_evidence = [{k: v for k, v in item.items() if k in {
            'id', 'kind', 'phase', 'description', 'image_index', 'control_steps',
            'frame_index', 'sim_time_s', 'width', 'height', 'readings', 'camera', 'available'
        }} for item in evidence if item.get('model_visible', True)]
        # Keep the original exception and exact local/combined line numbers.
        model_execution = copy.deepcopy(execution)
        model_execution['events'] = review_trace(model_execution['events'])
        context = {'task': request['step']['goal'],
                   'dataset': appearance_dataset(environment.get('environment')),
                   'program': request['program'], 'execution': model_execution,
                   **snapshots, 'evidence': model_evidence,
                   'robot_description': self.robot_description_loader()}
        if enabled:
            frame_camera = environment.get('camera', {}).get('name')
            for item in context['evidence']:
                if item['phase'] == 'during' and item['kind'] == 'rgb' and item.get('camera') != 'wrist' and isinstance(frame_camera, str):
                    item['camera'] = frame_camera
        context, images = prepare_model_input(context, images)
        # The normalized attachment order is before, during, after. Keep the
        # archived manifest and transcript indices aligned with the actual call.
        projected_by_id = {item['id']: item for item in context['evidence']}
        for item in evidence:
            projected_item = projected_by_id.get(item['id'], {})
            if item['kind'] == 'robot_state':
                item.update(model_visible=False, available=False)
            if 'camera' in projected_item:
                item['camera'] = projected_item['camera']
            if 'image_index' in projected_item:
                item['image_index'] = projected_item['image_index']
                item['available'] = True
            elif item['kind'] in {'rgb', 'depth'}:
                item.pop('image_index', None)
                item['available'] = False
        return context, images, evidence

    def _add_frames(self, run_path, request, events, evidence, images, *,
                    observation_config=None, capabilities=None, capture_run_id=None):
        """Use trusted keyframe events and actual control ticks; never glob unrelated frames.

        Add up to four during-step event-boundary/uniform RGB samples.
        Before/after RGB and depth are already supplied from sensor snapshots.
        Sparse coverage is explicitly disclosed; no continuity claim is implied.
        """
        from PIL import Image

        start = request['execution'].get('control_steps_before')
        end = request['execution'].get('control_steps_after')
        if type(start) is not int or type(end) is not int or end < start:
            return
        candidates, boundaries = {}, []
        active, latest = False, None
        for event in events:
            data = event.get('data') or {}
            if event.get('type') == 'subtask_start':
                active = data.get('step_id') == request['step']['id']
            if event.get('type') == 'frame':
                tick = data.get('control_steps')
                if type(tick) is int and start <= tick <= end and (active or tick == start):
                    ref = event.get('frame_path')
                    if isinstance(ref, str):
                        candidates[tick] = event
                        latest = tick
            if active and event.get('type') == 'primitive_end' and latest is not None:
                boundaries.append(latest)
        if not candidates:
            return
        ticks = sorted(candidates)
        middle = [tick for tick in ticks if start < tick < end]
        # Keep action boundaries first; fill gaps with uniform samples.
        chosen = sorted({tick for tick in boundaries if tick in middle})
        if len(chosen) > 4:
            chosen = [chosen[round(i * (len(chosen) - 1) / 3)] for i in range(4)]
        if len(chosen) < 4 and middle:
            samples = [middle[round(i * (len(middle) - 1) / 3)] for i in range(4)]
            chosen += [tick for tick in dict.fromkeys(samples) if tick not in chosen][:4 - len(chosen)]
        for tick in sorted(chosen):
            event = candidates[tick]
            reference = event['frame_path']
            prefix = 'keyframes/' if reference.startswith('keyframes/') else 'frames/'
            path = artifact(run_path, reference, prefix=prefix, suffix='.jpg')
            with Image.open(path) as image:
                width, height = image.size
                if image.format != 'JPEG' or max(image.size) > 2048:
                    raise ValueError('Invalid recorded RGB frame.')
                image.verify()
            phase = 'before' if tick == start else 'after' if tick == end else 'during'
            identifier = phase + '-scene' if phase != 'during' else f'during-rgb-{tick}'
            entry = {'id': identifier, 'kind': 'rgb', 'phase': phase,
                     'description': 'Recorded scene RGB sample. Sampling does not establish continuous visibility.',
                     'control_steps': tick, 'width': width, 'height': height,
                     'image_index': len(images), 'artifact_ref': event['frame_path'],
                     'sha256': digest(path), 'model_visible': True}
            sim_time = (event.get('data') or {}).get('sim_time_s')
            if type(sim_time) in (float, int) and math.isfinite(sim_time) and sim_time >= 0:
                entry['sim_time_s'] = sim_time
            if type(event.get('frame_index')) is int and event['frame_index'] >= 0:
                entry['frame_index'] = event['frame_index']
            evidence.append(entry)
            images.append(path.read_bytes())
            if (observation_config or {}).get('wrist_rgb_enabled'):
                from cap_policy.robotics.observation import load_wrist_image, wrist_supported

                payload, wrist = load_wrist_image(
                    run_path, {'control_steps': tick,
                               'additional_cameras': (event.get('data') or {}).get('additional_cameras', {})},
                    run_id=capture_run_id, enabled=True, supported=wrist_supported(capabilities))
                paired = {'id': f'during-wrist-rgb-{tick}', 'kind': 'rgb', 'phase': 'during',
                          'camera': 'wrist', 'control_steps': tick,
                          'description': 'Wrist RGB captured at the same control tick as the scene RGB sample.',
                          'model_visible': payload is not None, 'available': payload is not None,
                          'status': wrist['status']}
                if 'sim_time_s' in entry:
                    paired['sim_time_s'] = entry['sim_time_s']
                if payload is not None:
                    paired.update({k: v for k, v in wrist.items() if k != 'camera'})
                    paired['image_index'] = len(images)
                    images.append(payload)
                else:
                    paired['reason'] = wrist.get('reason', 'Wrist RGB is unavailable for this frame.')
                evidence.append(paired)

    async def _verify(self, context, images, config, stop_event, on_event, *, specification_scope=None):
        if stop_event.is_set():
            raise asyncio.CancelledError()
        options = {}
        binding = specification_scope or {}
        cache_key = None
        if binding.get('task_scope') and binding.get('step_id'):
            cache_key = hashlib.sha256(json.dumps({
                'task_scope': binding['task_scope'], 'step_id': binding['step_id'],
                'task': context['task'], 'model': config.specification_model or config.model,
                'reasoning': (config.specification_reasoning_effort if config.specification_model
                              else config.reasoning_effort),
                'reasoning_adapter': (config.specification_reasoning_adapter if config.specification_model
                                      else config.reasoning_adapter),
                'plugin': self.plugin.version, 'schema': specification_output_format(),
                'prompt': PROMPTS['verifier_spec'],
            }, sort_keys=True).encode()).hexdigest()
            with self._specification_lock:
                cached = copy.deepcopy(self._specifications.get(cache_key))
            if cached is not None:
                options['specification'] = cached
                on_event('specification_reused', {'cache_key': cache_key})
        def persist(kind, payload):
            on_event(kind, payload)
            if kind == 'specification' and cache_key is not None:
                with self._specification_lock:
                    self._specifications[cache_key] = copy.deepcopy(payload)
                    self._specifications.move_to_end(cache_key)
                    while len(self._specifications) > 128:
                        self._specifications.popitem(last=False)
        if config.specification_model:
            options['specification_client'] = self.client_factory(replace(
                config, model=config.specification_model, supports_images=False,
                reasoning_effort=config.specification_reasoning_effort,
                reasoning_adapter=config.specification_reasoning_adapter))
        job = asyncio.create_task(self.plugin.verify(
            context, images, self.client_factory(config), on_event=persist, **options))
        started = time.monotonic()
        deadline = verification_timeout_seconds(config.timeout_seconds)
        try:
            while not job.done():
                if stop_event.is_set():
                    raise asyncio.CancelledError()
                if deadline is not None and time.monotonic() - started > deadline:
                    raise AgentError('Verifier model deadline exceeded.')
                await asyncio.wait({job}, timeout=0.05)
            if stop_event.is_set():
                raise asyncio.CancelledError()
            return await job
        finally:
            if not job.done():
                job.cancel()
            await asyncio.gather(job, return_exceptions=True)

    def process(self, run_path, request, events, stop_event, config):
        """Called on one parent thread, while the simulator waits at its step gate."""
        run_path = Path(run_path)
        request_id = request['request_id']
        if not re.fullmatch(r'step-\d{3}', request_id):
            raise ValueError('Invalid verification request ID.')
        relative = 'verification/' + request_id + '/report.json'
        binding = {'run_id': run_path.name, 'step_id': request['step']['id'],
                   'program_id': request['program']['id'], 'source_hash': request['program']['source_hash']}
        record = {'schema_version': 3, 'request_id': request_id, 'status': 'verifying',
                  'step': request['step'], 'step_index': request['step_index'], 'binding': binding,
                  'execution': request['execution'], 'evidence': [], 'report_ref': relative,
                  'created_at': stamp(), 'updated_at': stamp(), 'model_calls': 0,
                  'agent': config.public(), 'plugin': {'id': self.plugin.id, 'version': self.plugin.version},
                  'execution_feedback_used_for_repair': False}
        context = None
        directory = run_path / 'verification' / request_id
        log = ModelIO(directory, config.secret_values())
        try:
            execution_ref = 'verification/' + request_id + '/execution.json'
            execution = copy.deepcopy(request['execution'])
            execution['events'] = action_trace(events, request['step']['id'])
            write_report(run_path / execution_ref, execution)
            record.update(execution=execution, evidence=[{
                'id': 'execution', 'kind': 'execution', 'phase': 'during',
                'description': 'Interpreter outcome and allowlisted action/perception trace.',
                'artifact_ref': execution_ref, 'sha256': digest(run_path / execution_ref),
            }])
            context, images, evidence = self._input(run_path, request, events)
            from cap_policy.robotics.observation import (
                actual_visual_mode,
                observation_config,
                requested_visual_mode,
            )
            environment_path = run_path / 'environment.json'
            environment = json.loads(environment_path.read_text()) if environment_path.exists() else {}
            obs_config = observation_config(environment.get('observation_config'))
            labels = compact_review_context(context)['images']
            record.update(evidence=evidence, observation_config=obs_config,
                          requested_visual_mode=requested_visual_mode(obs_config),
                          camera_capabilities=environment.get('camera_capabilities', {}),
                          actual_visual_mode=actual_visual_mode(labels), actual_images=labels)
            # Archive only selected image evidence beside the agent transcript.
            image_records = []
            for item in evidence:
                if 'image_index' not in item:
                    continue
                source = run_path / item['artifact_ref']
                group = 'keyframes' if item['artifact_ref'].startswith(('frames/', 'keyframes/')) else 'sensors'
                destination = directory / group / source.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
                image_records.append({'image_index': item['image_index'], 'evidence_id': item['id'],
                    'artifact_ref': destination.relative_to(directory).as_posix(),
                    'source_ref': item['artifact_ref'], 'sha256': digest(destination)})
            write_report(directory / 'image-evidence.json', {'images': image_records})
            compact = compact_review_context(context)
            write_report(run_path / ('verification/' + request_id + '/input.json'), compact)
            record['input_sha256'] = hashlib.sha256(json.dumps(compact, sort_keys=True).encode()).hexdigest()
            if not write_report(run_path / relative, record):
                existing = json.loads((run_path / relative).read_text())
                return {'request_id': request_id, 'report': existing, 'report_ref': relative}
            def on_event(kind, payload):
                if stop_event.is_set():
                    raise asyncio.CancelledError()
                serialized = json.dumps(payload, ensure_ascii=False)
                if any(secret in serialized for secret in config.secret_values()):
                    raise AgentError('Verifier response contained credential material and was not saved.')
                if kind == 'specification':
                    ref = f'verification/{request_id}/specification.json'
                    write_report(run_path / ref, payload)
                    record.update(specification=payload, specification_ref=ref)
                elif kind == 'specification_reused':
                    record['specification_reused'] = True
                    record['specification_cache_key'] = payload['cache_key']
                elif kind == 'json_output_retry':
                    record.setdefault('json_output_retries', []).append(payload)
                elif kind == 'model_request':
                    log.request(payload)
                elif kind == 'model_timeout':
                    record.setdefault('model_timeouts', []).append(payload)
                    log.timeout(payload)
                elif kind == 'input':
                    record['model_calls'] += 1
                    stage = payload['stage']
                    by_id = {item['evidence_id']: item for item in image_records}
                    log.input(stage, payload['system'], payload['user'],
                              [by_id[eid] for eid in payload['image_evidence_ids']])
                    attempt = payload.get('attempt', 1)
                    suffix = '' if attempt == 1 else f'-attempt-{attempt}'
                    ref = f'verification/{request_id}/model-input-{stage}{suffix}.json'
                    write_report(run_path / ref, payload)
                    record.setdefault('model_inputs', []).append({
                        'stage': stage, 'attempt': attempt, 'artifact_ref': ref, 'sha256': digest(run_path / ref),
                        'image_evidence_ids': payload['image_evidence_ids']})
                elif kind == 'response':
                    if payload.get('stage') == 'review':
                        try:
                            raw_output = parse_verifier_json(payload['response']['text'])
                        except (AgentError, TypeError, ValueError, KeyError):
                            raw_output = None
                        if isinstance(raw_output, dict):
                            # Keep the model's explanation even if local validation
                            # later fails. It never authorizes advancement.
                            record['model_output'] = raw_output
                    stage, response = payload['stage'], payload['response']
                    ref = f'verification/{request_id}/model-io.txt'
                    raw = response.get('text', '')
                    location = log.output(raw)
                    record.setdefault('model_responses', []).append({
                        **location, 'stage': stage, 'attempt': payload.get('attempt', 1), 'artifact_ref': ref,
                        'model': response.get('model'), 'usage': response.get('usage', {})})
                    record['raw_response_ref'] = ref
                if not write_report(run_path / relative, record):
                    raise asyncio.CancelledError()

            result = asyncio.run(self._verify(context, images, config, stop_event, on_event,
                                             specification_scope={
                                                 'task_scope': str(run_path.parent.parent.resolve()),
                                                 'step_id': request['step']['id']}))
            if any(secret in json.dumps(result, ensure_ascii=False) for secret in config.secret_values()):
                raise AgentError('Verifier response contained credential material and was not saved.')
            if stop_event.is_set():
                raise asyncio.CancelledError()
            record.update(result)
        except asyncio.CancelledError:
            record.update(verification_failure('Verification cancelled by the run controller.'),
                          interruption='cancelled')
        except (AgentError, ValueError, TypeError, KeyError, OSError) as exc:
            reason = config.redact(str(exc)) if isinstance(exc, AgentError) else 'Verifier evidence or response could not be validated.'
            record.update(verification_failure(reason))
            record['verification_error'] = reason
        except Exception:  # noqa: BLE001 - retain a bounded, sanitized failure record
            record.update(verification_failure('Verifier service failed unexpectedly.'))
            record['verification_error'] = 'Verifier service failed unexpectedly.'
        log.interrupted('验证已中止或失败，未收到完整模型回复；详情见 report.json。')
        record['advancement_allowed'] = bool(
            record.get('result_validated') and record.get('verdict') == 'pass'
            and request['execution']['status'] == 'completed' and not request['execution'].get('error'))
        record.update(status='error' if record.get('verification_error') else 'complete', updated_at=stamp())
        if not write_report(run_path / relative, record):
            record = json.loads((run_path / relative).read_text())
        return {'request_id': request_id, 'report': record, 'report_ref': relative}
