"""Compatibility imports for clients that used the SAM3 image tool."""
from skillfactory.tools.sam31 import (
    DEFAULT_URL, MODEL_ID, MODEL_REVISION, SOURCE_REVISION,
    Sam31Client as Sam3Client, validate_description,
)
from skillfactory.tools.segmentation import ToolError

__all__ = ['DEFAULT_URL', 'MODEL_ID', 'MODEL_REVISION', 'SOURCE_REVISION',
           'Sam3Client', 'ToolError', 'validate_description']
