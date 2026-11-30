"""Wait for the asynchronous RTX buffers before Lab reshapes the first frame."""
from __future__ import annotations

import math
import time


def wait_for_first_frame(annotators, render, *, timeout=60.0):
    """Render without stepping physics until every attached buffer exists."""
    annotators = tuple(annotators)
    deadline = time.monotonic() + timeout
    while True:
        ready = True
        for annotator in annotators:
            output = annotator.get_data()
            if isinstance(output, dict):
                output = output.get('data')
            shape = getattr(output, 'shape', ())
            if not shape or math.prod(shape) == 0:
                ready = False
                break
        if ready:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError('RTX camera did not produce its first RGB-D frame within 60 seconds')
        render()


def ready_camera_type():
    """Import simulator classes only inside the initialized native worker."""
    from isaaclab.sensors import Camera
    from isaaclab.sim import SimulationContext

    class ReadyCamera(Camera):
        def _create_annotator_data(self):
            wait_for_first_frame(
                (annotator for values in self._rep_registry.values() for annotator in values),
                SimulationContext.instance().render)
            return super()._create_annotator_data()

    return ReadyCamera
