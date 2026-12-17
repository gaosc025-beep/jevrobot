#!/usr/bin/env python3
"""Exercise JevRobot's SAM3.1 installation against the bundled moving-book clip."""
import json
import time
from contextlib import closing

import imageio_ffmpeg
import numpy as np

from cap_policy import PROJECT_ROOT
from cap_policy.robotics.capabilities import runtime_skills


def iou(first, second):
    return float(np.count_nonzero(first & second) / np.count_nonzero(first | second))


def main():
    skills = runtime_skills()
    if not hasattr(skills, 'start_video_tracking'):
        raise SystemExit('SAM3.1 is not installed; run scripts/setup_sam31.py first')
    path = PROJECT_ROOT / 'src/jev_robot/static/showcase/book/episode.mp4'
    with closing(imageio_ffmpeg.read_frames(str(path), output_params=['-threads', '1'])) as frames:
        width, height = next(frames)['size']

        def rgb(raw):
            return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)

        first = {'rgb': rgb(next(frames))}
        initial = skills.segment_object_text(first, 'book')['instances']
        if len(initial) != 1:
            raise SystemExit('Expected one book from the initial text prompt')
        mask = initial[0]['mask']
        boxed = skills.segment_object(first, initial[0]['box_xyxy'])['instances']
        box_iou = iou(mask, boxed[0]['mask']) if boxed else 0.
        if box_iou < .8:
            raise SystemExit(f'Box and text prompts disagree (IoU={box_iou:.3f})')

        times, centers = [], []
        check_iou = 0.
        with closing(skills.start_video_tracking(first['rgb'], {'book': mask})) as tracking:
            for index, raw in enumerate(frames, 1):
                frame = rgb(raw)
                started = time.perf_counter()
                tracked = tracking.update(frame).get('book')
                times.append(time.perf_counter() - started)
                if tracked is not None:
                    centers.append(float(np.nonzero(tracked['mask'])[1].mean()))
                    if index == 280:
                        check = skills.segment_object_text({'rgb': frame}, 'book')['instances']
                        check_iou = max((iou(tracked['mask'], item['mask']) for item in check), default=0.)
                if index == 390:
                    break
    if (len(times) != 390 or len(centers) < .98 * len(times) or check_iou < .8
            or centers[0] - centers[-1] < 100):
        raise SystemExit(f'Video tracking did not match the clip: {len(centers)}/{len(times)} masks, '
                         f'frame 280 IoU={check_iou:.3f}')
    print(json.dumps({'propagated_frames': len(times), 'visible_frames': len(centers),
                      'box_text_iou': round(box_iou, 3), 'frame_280_iou': round(check_iou, 3),
                      'book_displacement_x_px': round(centers[-1] - centers[0], 1),
                      'median_ms': round(float(np.median(times) * 1000), 1),
                      'p95_ms': round(float(np.percentile(times, 95) * 1000), 1)}, indent=2))


if __name__ == '__main__':
    main()
