"""Autostart standalone SAM3 without falling back to the InstructSAM decoder."""
import json
import os
import subprocess
from functools import partial

from cap_policy import PROJECT_ROOT
from skillfactory.tools.lifecycle import _ensure_service, _service_state
from skillfactory.tools.sam3 import MODEL_ID, MODEL_REVISION, SOURCE_REVISION
from skillfactory.tools.sam3_backend import CHECKPOINT, MODEL_DIR, PYTHON, SAM3_ROOT, SOURCE_DIR
from skillfactory.tools.segmentation import ToolError


def check_installation():
    required = (PYTHON, SOURCE_DIR / 'sam3/model_builder.py', CHECKPOINT,
                MODEL_DIR / 'deployment.json')
    if not all(path.is_file() for path in required):
        raise ToolError('SAM3 is not ready. Run `.venv/bin/python scripts/setup_sam3.py '
                        '--model-source modelscope` for the public mirror, or use an authorized '
                        'Hugging Face account; or configure CAP_SAM3_URL. '
                        'No fallback to InstructSAM is performed.')
    manifest = json.loads((MODEL_DIR / 'deployment.json').read_text())
    if (manifest.get('model'), manifest.get('model_revision'), manifest.get('source_revision')) != (
            MODEL_ID, MODEL_REVISION, SOURCE_REVISION):
        raise ToolError('SAM3 deployment identity mismatch; rerun scripts/setup_sam3.py')


def _start(port, lock, log):
    environment = {**os.environ, 'PYTHONPATH': str(PROJECT_ROOT / 'src'), 'PYTHONUNBUFFERED': '1',
                   'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
    with log.open('ab') as stream:
        return subprocess.Popen(
            [str(PYTHON), '-m', 'skillfactory.tools', 'serve-sam3', '--port', str(port),
             '--device', environment.get('CAP_SAM3_DEVICE', 'cuda:0')],
            cwd=PROJECT_ROOT, env=environment, stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
            pass_fds=(lock.fileno(),))


def ensure_local_service(url, *, timeout=180):
    return _ensure_service(
        url, timeout=timeout, root=SAM3_ROOT, name='SAM3', check=check_installation, start=_start,
        state=partial(_service_state, model_id=MODEL_ID, model_revision=MODEL_REVISION,
                      name='SAM3', require_box=True))
