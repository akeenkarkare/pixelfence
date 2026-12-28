"""Boolean edit masks: construction, validation and morphology.

A mask is a ``bool`` array of shape ``(H, W)``. ``True`` means "this pixel may
change". Nothing in this module resizes a mask or guesses at intent: a mask of
the wrong shape, or with values that are not clearly binary, is rejected.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .errors import DimensionMismatchError, InvalidMaskError

MAX_RADIUS = 1024

Box = tuple[int, int, int, int]


def _hw(shape: Sequence[int]) -> tuple[int, int]:
    if len(shape) < 2:
        raise InvalidMaskError(f"shape must have at least two dimensions, got {tuple(shape)}")
    h, w = int(shape[0]), int(shape[1])
    if h <= 0 or w <= 0:
        raise InvalidMaskError(f"shape must be positive, got {tuple(shape)}")
    return h, w


def _check_radius(radius: int) -> int:
    if isinstance(radius, bool) or not isinstance(radius, (int, np.integer)):
        raise InvalidMaskError(f"radius must be an integer, got {radius!r}")
    if radius < 0 or radius > MAX_RADIUS:
        raise InvalidMaskError(f"radius must be between 0 and {MAX_RADIUS}, got {radius}")
    return int(radius)


def as_mask(mask: object, shape: Sequence[int] | None = None) -> np.ndarray:
    """Validate ``mask`` and return it as a contiguous bool ``(H, W)`` array.

    Accepts bool arrays, or integer arrays whose values are all in ``{0, 1}``
    or all in ``{0, 255}``. If ``shape`` (an image or mask shape) is given the
    mask must match its height and width exactly.
    """
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise InvalidMaskError(f"mask must be 2-D (H, W), got shape {arr.shape}")
    if arr.dtype == np.bool_:
        out = arr
    elif np.issubdtype(arr.dtype, np.integer):
        if np.isin(arr, (0, 1)).all() or np.isin(arr, (0, 255)).all():
            out = arr != 0
        else:
            raise InvalidMaskError(
                "mask is not binary: integer masks must contain only 0/1 or only 0/255"
            )
    else:
        raise InvalidMaskError(f"mask must be bool or integer, got dtype {arr.dtype}")
    if shape is not None and out.shape != _hw(shape):
        raise DimensionMismatchError(
            f"mask is {out.shape[1]}x{out.shape[0]} but the image is "
            f"{_hw(shape)[1]}x{_hw(shape)[0]} (width x height)"
        )
    return np.ascontiguousarray(out)


def load_mask(
    path: str | os.PathLike[str],
    *,
    shape: Sequence[int] | None = None,
    threshold: int | None = None,
) -> np.ndarray:
    """Load a mask image. White (255) is editable, black (0) is locked.

    A mask with intermediate grey values is rejected unless ``threshold`` is
    given, in which case pixels ``>= threshold`` are editable.
    """
    path = Path(path)
    try:
        with Image.open(path) as img:
            if img.mode not in ("1", "L", "P", "RGB"):
                raise InvalidMaskError(
                    f"{path}: mask mode {img.mode!r} is ambiguous; "
                    "use a greyscale or black-and-white image"
                )
            arr = np.array(ImageOps.exif_transpose(img).convert("L"), dtype=np.uint8)
    except FileNotFoundError:
        raise
    except (Image.UnidentifiedImageError, OSError) as exc:
        raise InvalidMaskError(f"cannot read mask {path}: {exc}") from exc
    if threshold is None:
        if not np.isin(arr, (0, 255)).all():
            raise InvalidMaskError(
                f"{path}: mask has grey values between black and white; "
                "pass a threshold (1-255) to binarise it explicitly"
            )
        mask = arr == 255
    else:
        if not 1 <= int(threshold) <= 255:
            raise InvalidMaskError(f"threshold must be between 1 and 255, got {threshold}")
        mask = arr >= int(threshold)
    return as_mask(mask, shape)


def empty(shape: Sequence[int]) -> np.ndarray:
    return np.zeros(_hw(shape), dtype=bool)


def full(shape: Sequence[int]) -> np.ndarray:
    return np.ones(_hw(shape), dtype=bool)


def from_bbox(shape: Sequence[int], box: Box) -> np.ndarray:
    """Mask for the rectangle ``(x0, y0, x1, y1)``; ``x1``/``y1`` are exclusive."""
    h, w = _hw(shape)
    try:
        x0, y0, x1, y1 = (int(v) for v in box)
    except (TypeError, ValueError) as exc:
        raise InvalidMaskError(f"bounding box must be four integers, got {box!r}") from exc
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise InvalidMaskError(
            f"bounding box {(x0, y0, x1, y1)} is empty or outside the {w}x{h} image"
        )
    mask = np.zeros((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def from_polygon(shape: Sequence[int], points: Sequence[tuple[float, float]]) -> np.ndarray:
    """Mask for the polygon through ``points`` given as ``(x, y)`` pairs."""
    h, w = _hw(shape)
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) < 3:
        raise InvalidMaskError("a polygon needs at least three points")
    canvas = Image.new("1", (w, h), 0)
    ImageDraw.Draw(canvas).polygon(pts, fill=1)
    return np.array(canvas, dtype=bool)


def _same_shape(masks: Sequence[object]) -> list:
    if not masks:
        raise InvalidMaskError("at least one mask is required")
    out = [as_mask(m) for m in masks]
    for m in out[1:]:
        if m.shape != out[0].shape:
            raise DimensionMismatchError(
                f"masks have different shapes: {out[0].shape} and {m.shape}"
            )
    return out


def union(*masks: object) -> np.ndarray:
    out = _same_shape(masks)
    return np.logical_or.reduce(out)


def intersection(*masks: object) -> np.ndarray:
    out = _same_shape(masks)
    return np.logical_and.reduce(out)


def subtract(mask: object, protected: object) -> np.ndarray:
    """Remove ``protected`` pixels from ``mask``. Protection always wins."""
    m, p = _same_shape([mask, protected])
    return m & ~p


def _dilate_axis(mask: np.ndarray, radius: int, axis: int) -> np.ndarray:
    out = mask.copy()
    size = mask.shape[axis]
    for shift in range(1, min(radius, size - 1) + 1):
        lo = [slice(None), slice(None)]
        hi = [slice(None), slice(None)]
        lo[axis] = slice(None, -shift)
        hi[axis] = slice(shift, None)
        out[tuple(hi)] |= mask[tuple(lo)]
        out[tuple(lo)] |= mask[tuple(hi)]
    return out


def dilate(mask: object, radius: int) -> np.ndarray:
    """Grow the mask by ``radius`` pixels (square neighbourhood).

    This enlarges the editable region, so it only ever happens when a caller
    asks for it explicitly.
    """
    m = as_mask(mask)
    radius = _check_radius(radius)
    if radius == 0:
        return m.copy()
    return _dilate_axis(_dilate_axis(m, radius, 0), radius, 1)


def erode(mask: object, radius: int) -> np.ndarray:
    """Shrink the mask by ``radius`` pixels (square neighbourhood).

    The image border does not count as a mask edge: a mask touching the border
    is not eroded from that side.
    """
    m = as_mask(mask)
    radius = _check_radius(radius)
    if radius == 0:
        return m.copy()
    return ~dilate(~m, radius)


def feather_weights(mask: object, radius: int) -> tuple[np.ndarray, int]:
    """Integer blend weights for feathering strictly inside the mask.

    Returns ``(depth, denominator)``. ``depth`` is 0 everywhere outside the
    mask, 1 on the mask's edge pixels and rises by 1 per pixel inwards up to
    ``denominator = radius + 1``. The candidate's blend weight at a pixel is
    ``depth / denominator``, so the feather never reaches outside the mask.
    """
    m = as_mask(mask)
    radius = _check_radius(radius)
    depth = m.astype(np.uint16)
    current = m
    for _ in range(radius):
        current = erode(current, 1)
        if not current.any():
            break
        depth += current
    return depth, radius + 1


def from_image_array(array: np.ndarray, *, threshold: int | None = None) -> np.ndarray:
    """Turn a normalised greyscale image array into a mask. White is editable.

    Same rules as :func:`load_mask`: grey values are rejected unless a
    ``threshold`` is given.
    """
    rgb = np.asarray(array)[..., :3]
    grey = rgb[..., 0]
    if not (np.array_equal(grey, rgb[..., 1]) and np.array_equal(grey, rgb[..., 2])):
        raise InvalidMaskError("mask image must be greyscale (black, white or grey)")
    if threshold is None:
        if not np.isin(grey, (0, 255)).all():
            raise InvalidMaskError(
                "mask image has grey values between black and white; "
                "pass a threshold (1-255) to binarise it explicitly"
            )
        return np.ascontiguousarray(grey == 255)
    if not 1 <= int(threshold) <= 255:
        raise InvalidMaskError(f"threshold must be between 1 and 255, got {threshold}")
    return np.ascontiguousarray(grey >= int(threshold))
