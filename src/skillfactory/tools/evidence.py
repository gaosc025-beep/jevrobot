"""Persist exact segmentation pixels for the workbench without changing policy results."""
from pathlib import Path

import numpy as np
from PIL import Image

from skillfactory.tools.segmentation import encode_jpeg

COLORS = ((40, 210, 170), (255, 181, 71), (110, 160, 255), (239, 120, 170),
          (190, 160, 255), (100, 215, 240))


def save_segmentation_evidence(directory, call_id, observation, instances):
    root = Path(directory)
    relative = Path('perception') / call_id
    target = root / relative
    target.mkdir(parents=True, exist_ok=True)
    # Match the JPEG bytes sent by the segmentation client.
    (target / 'input.jpg').write_bytes(encode_jpeg(observation['rgb']))
    records = []
    for index, instance in enumerate(instances):
        record = {key: value for key, value in instance.items() if key != 'mask'}
        mask = np.asarray(instance['mask'], dtype=bool)
        mask_name, overlay_name = f'mask-{index:03d}.png', f'overlay-{index:03d}.png'
        Image.fromarray(mask.astype(np.uint8) * 255).save(target / mask_name)
        color = COLORS[index % len(COLORS)]
        overlay = np.zeros((*mask.shape, 4), dtype=np.uint8)
        overlay[mask] = (*color, 135)
        Image.fromarray(overlay).save(target / overlay_name)
        record.update(mask_ref=(relative / mask_name).as_posix(),
                      overlay_ref=(relative / overlay_name).as_posix(),
                      color='#' + ''.join(f'{value:02x}' for value in color))
        records.append(record)
    return {'input_rgb_ref': (relative / 'input.jpg').as_posix(), 'instances': records}
