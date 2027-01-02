"""Optional vision-model helpers: suggest a region, give an opinion on an edit."""

from .base import (
    Answer,
    VisionError,
    VisionModel,
    available_vision_models,
    get_vision_model,
)
from .judge import judge_edit, record_judgement
from .locate import find_region
from .segment import Segmenter, available_segmenters, get_segmenter, shape_region

__all__ = [
    "Answer",
    "Segmenter",
    "VisionError",
    "VisionModel",
    "available_segmenters",
    "available_vision_models",
    "find_region",
    "get_segmenter",
    "get_vision_model",
    "judge_edit",
    "record_judgement",
    "shape_region",
]
