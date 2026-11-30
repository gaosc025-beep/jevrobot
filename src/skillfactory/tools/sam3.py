"""Text and box clients for standalone official SAM3 image segmentation."""
import os

from skillfactory.tools.segmentation import SegmentationClient, ToolError

MODEL_ID = 'facebook/sam3'
MODEL_REVISION = '3c879f39826c281e95690f02c7821c4de09afae7'
SOURCE_REVISION = '7f473cfd983d5eb43040ff608f66bff0d7bdcb53'
DEFAULT_URL = 'http://127.0.0.1:8767'


def validate_description(description):
    if (not isinstance(description, str) or not description.strip()
            or len(description) > 4096):
        raise ValueError('Description must contain 1..4096 characters')
    return description


class Sam3Client(SegmentationClient):
    tool_name = 'SAM3'
    expected_model = (MODEL_ID, MODEL_REVISION)

    def __init__(self, url=None, **kwargs):
        super().__init__(url or os.environ.get('CAP_SAM3_URL') or DEFAULT_URL, **kwargs)

    def segment(self, rgb, description, *, min_score=0.3):
        description = validate_description(description)
        result = super().segment(rgb, description, min_score=min_score)
        if (result.get('prompt_type') != 'text'
                or result.get('input_description') != description):
            raise ToolError('SAM3 text prompt identity does not match; restart/update the service')
        return result

    def _ensure_service(self):
        from skillfactory.tools.sam3_lifecycle import ensure_local_service

        return ensure_local_service(self.url, timeout=self.startup_timeout)
