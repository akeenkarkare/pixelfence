"""Views of an image for a person or model to look at: crop, zoom and grid.

A view is for looking only. It may be scaled, flattened onto white and drawn
on, so it is never used as edit input. Coordinates reported and drawn are
always pixels of the full-size source image.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .errors import InvalidMaskError
from .image import validate_image
from .masks import from_bbox

DEFAULT_MAX_SIDE = 1024
MAX_ZOOM = 16
MIN_GRID_SPACING = 24  # displayed pixels between grid lines
GRID_COLOR = (0, 200, 255)


def _flatten(array: np.ndarray) -> np.ndarray:
    if array.shape[2] == 3:
        return array
    alpha = array[..., 3:4].astype(np.uint16)
    rgb = array[..., :3].astype(np.uint16)
    return ((rgb * alpha + 255 * (255 - alpha) + 127) // 255).astype(np.uint8)


def render_view(
    array: np.ndarray,
    *,
    crop: Sequence[int] | None = None,
    grid: int | None = None,
    max_side: int = DEFAULT_MAX_SIDE,
) -> tuple[np.ndarray, dict]:
    """Return ``(rgb_view, info)`` for an image.

    ``crop`` is ``(x0, y0, x1, y1)`` in source pixels (far edges exclusive);
    a cropped view is enlarged with hard pixel edges so details are visible.
    ``grid`` draws labelled lines every that many source pixels. An uncropped,
    grid-free image that already fits is returned unscaled.
    """
    array = validate_image(array)
    h, w = array.shape[:2]
    if crop is None:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        from_bbox(array.shape, tuple(crop))  # validates
        x0, y0, x1, y1 = (int(v) for v in crop)
    view_w, view_h = x1 - x0, y1 - y0
    longest = max(view_w, view_h)

    image = Image.fromarray(_flatten(array[y0:y1, x0:x1]))
    scale = 1.0
    if longest > max_side:
        scale = max_side / longest
        size = (max(1, round(view_w * scale)), max(1, round(view_h * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)
    elif crop is not None or grid:
        factor = min(MAX_ZOOM, max_side // longest)
        if factor > 1:
            scale = float(factor)
            image = image.resize((view_w * factor, view_h * factor), Image.Resampling.NEAREST)

    step = None
    if grid:
        if isinstance(grid, bool) or int(grid) < 1:
            raise InvalidMaskError(f"grid must be a positive number of pixels, got {grid!r}")
        step = int(grid)
        if step * scale < MIN_GRID_SPACING:
            raise InvalidMaskError(
                f"a {step}px grid is too fine for this view; use at least "
                f"{math.ceil(MIN_GRID_SPACING / scale)}, or crop to a smaller area"
            )
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=12)
        for gx in range(math.ceil(x0 / step) * step, x1, step):
            dx = round((gx - x0) * scale)
            draw.line([(dx, 0), (dx, image.height)], fill=GRID_COLOR, width=1)
            draw.text((dx + 2, 1), str(gx), font=font, fill="white", stroke_width=2, stroke_fill="black")
        for gy in range(math.ceil(y0 / step) * step, y1, step):
            dy = round((gy - y0) * scale)
            draw.line([(0, dy), (image.width, dy)], fill=GRID_COLOR, width=1)
            draw.text((2, dy + 1), str(gy), font=font, fill="white", stroke_width=2, stroke_fill="black")

    info = {"shown_region": [x0, y0, x1, y1], "scale": round(scale, 4), "grid": step}
    return np.array(image, dtype=np.uint8), info


def padded_box(box: Sequence[int], shape: Sequence[int], *, margin: float = 0.35, minimum: int = 12) -> list[int]:
    """Grow ``box`` by a margin on every side, clamped to the image."""
    h, w = int(shape[0]), int(shape[1])
    x0, y0, x1, y1 = (int(v) for v in box)
    pad = max(minimum, round(margin * max(x1 - x0, y1 - y0)))
    return [max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)]
