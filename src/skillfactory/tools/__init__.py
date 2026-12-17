"""Optional external perception tools; importing the client never imports torch."""
from skillfactory.tools.sam31 import Sam31Client
from skillfactory.tools.segmentation import ToolError, mask_points

Sam3Client = Sam31Client

__all__ = ['Sam31Client', 'Sam3Client', 'ToolError', 'mask_points']
