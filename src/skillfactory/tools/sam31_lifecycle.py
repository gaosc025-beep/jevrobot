"""Autostart the isolated SAM3.1 video inference service."""
from __future__ import annotations

import os
import subprocess
from functools import partial

from cap_policy import PROJECT_ROOT
from skillfactory.tools.lifecycle import _ensure_service, _service_state
from skillfactory.tools.sam31 import MODEL_ID, MODEL_REVISION
from skillfactory.tools.sam31_backend import CHECKPOINT, MODEL_DIR, PYTHON, SAM31_ROOT, SOURCE_DIR
from skillfactory.tools.segmentation import ToolError


def check_installation():
    required = (PYTHON, SOURCE_DIR / 'sam3/model_builder.py', CHECKPOINT,
                MODEL_DIR / 'deployment.json', MODEL_DIR / 'LICENSE')
    if not all(path.is_file() for path in required):
        raise ToolError('SAM3.1 is not ready. Run `.venv/bin/python scripts/setup_sam31.py` '
                        'with `--blackwell` for Blackwell GPUs before starting inference.')


def _start(port, lock, log):
    environment = {**os.environ, 'PYTHONPATH': str(PROJECT_ROOT / 'src'),
                   'PYTHONUNBUFFERED': '1', 'HF_HUB_OFFLINE': '1',
                   'TRANSFORMERS_OFFLINE': '1'}
    with log.open('ab') as stream:
        return subprocess.Popen(
            [str(PYTHON), '-m', 'skillfactory.tools', 'serve-sam31', '--port', str(port),
             '--device', environment.get('CAP_SAM31_DEVICE', 'cuda:0')],
            cwd=PROJECT_ROOT, env=environment, stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
            pass_fds=(lock.fileno(),))


def ensure_local_service(url, *, timeout=240):
    return _ensure_service(
        url, timeout=timeout, root=SAM31_ROOT, name='SAM3.1', check=check_installation,
        start=_start,
        state=partial(_service_state, model_id=MODEL_ID, model_revision=MODEL_REVISION,
                      name='SAM3.1', require_box=True, require_tracking=True))
