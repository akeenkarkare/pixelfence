"""Narrow a box to the outline of the object inside it.

A rectangle around an object also covers whatever sits next to it. When an
image model changes those neighbours too, the fenced result shows a visible
rectangle. A segmentation model can trace the object instead, so only the
object's own pixels are open to change.

The outline is a model's estimate. It is only ever used to *narrow* a region
the caller already authorized: every pixel it returns outside the box is
discarded, so shaping can never open up pixels the box did not.
"""

from __future__ import annotations

import importlib
from typing import Protocol, runtime_checkable

import numpy as np

from ..core.errors import InvalidMaskError
from ..core.masks import _check_radius, dilate, from_bbox
from .base import VisionError

#: Below this share of the box, the outline is treated as "no object found".
MIN_FRACTION = 0.02
DEFAULT_GROW = 3


@runtime_checkable
class Segmenter(Protocol):
    name: str

    def outline(self, image: np.ndarray, box: tuple) -> tuple[np.ndarray, float | None]:
        """Boolean mask (height, width) of the object in ``box`` and a confidence, if any."""
        ...


_SEGMENTERS: dict[str, str] = {
    "sam2-local": "pixelfence.vision.sam2:create",
}


def available_segmenters() -> list[str]:
    return sorted(_SEGMENTERS)


def get_segmenter(name: str = "sam2-local", **options) -> Segmenter:
    try:
        module_name, factory_name = _SEGMENTERS[name].split(":")
    except KeyError:
        known = ", ".join(available_segmenters())
        raise VisionError(f"unknown segmenter {name!r} (available: {known})") from None
    try:
        factory = getattr(importlib.import_module(module_name), factory_name)
    except ImportError as exc:
        raise VisionError(f"segmenter {name!r} is not installed ({exc})") from exc
    return factory(**options)


def shape_region(
    image: np.ndarray,
    boxes: list[tuple],
    segmenter: Segmenter,
    *,
    grow: int = DEFAULT_GROW,
) -> tuple[np.ndarray | None, dict]:
    """Shape each box to the object inside it.

    Returns ``(mask, info)``. The mask is a subset of the boxes. If the
    segmenter finds no object in some box, the mask is ``None`` and
    ``info["status"]`` is ``"not_found"``: the caller decides what to do, and
    the box is never used as a silent fallback.
    """
    if not boxes:
        raise InvalidMaskError("shaping needs at least one box")
    grow = _check_radius(grow)
    height, width = image.shape[:2]
    rgb = np.ascontiguousarray(image[..., :3])
    combined = np.zeros((height, width), dtype=bool)
    regions = []
    status = "shaped"
    for box in boxes:
        inside = from_bbox(image.shape, tuple(box))
        outline, score = segmenter.outline(rgb, tuple(int(v) for v in box))
        outline = np.asarray(outline)
        if outline.shape != (height, width) or outline.dtype != bool:
            raise VisionError(
                f"segmenter {segmenter.name!r} returned a {outline.dtype} mask of shape "
                f"{outline.shape}; expected a boolean mask of shape {(height, width)}"
            )
        shaped = dilate(outline & inside, grow) & inside if grow else outline & inside
        fraction = float(shaped.sum()) / float(inside.sum())
        found = fraction >= MIN_FRACTION
        if not found:
            status = "not_found"
        else:
            combined |= shaped
        entry = {
            "box": [int(v) for v in box],
            "kept_percent": round(100 * fraction, 2),
            "found": found,
        }
        if isinstance(score, (int, float)) and np.isfinite(score):
            entry["model_score"] = round(float(score), 3)
        regions.append(entry)
    info = {
        "method": "segmentation_model",
        "model": segmenter.name,
        "status": status,
        "grow": grow,
        "regions": regions,
        "note": (
            "Each box was narrowed to a segmentation model's outline of the object in "
            "it. The outline is an estimate and can miss part of the object. It only "
            "removes pixels from the region you gave; it never adds any outside it."
        ),
    }
    if status == "not_found":
        return None, info
    if (combined & ~np.any([from_bbox(image.shape, tuple(b)) for b in boxes], axis=0)).any():
        raise VisionError("shaped region escaped its boxes; refusing to use it")
    return combined, info
