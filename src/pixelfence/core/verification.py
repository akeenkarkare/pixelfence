"""Verification: prove what changed and what did not.

Pixel preservation is a mathematical fact about two arrays and a mask. It says
nothing about whether the requested edit was actually carried out, so
``semantic_verification`` stays ``"not_verified"`` unless a real check ran.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np

from .errors import DimensionMismatchError, InvalidMaskError, PreservationError
from .image import image_hash, validate_image
from .masks import as_mask

Box = tuple[int, int, int, int]

_MAX_RUNS = 200_000
AUTHORIZED_COLOR = (0, 220, 90)
UNAUTHORIZED_COLOR = (255, 40, 40)
OVERLAY_COLOR = (255, 0, 200)


def changed_mask(original: np.ndarray, result: np.ndarray) -> np.ndarray:
    """Bool ``(H, W)`` mask of pixels where any channel differs."""
    original = validate_image(original)
    result = validate_image(result)
    if original.shape != result.shape:
        raise DimensionMismatchError(
            f"images have different shapes: {original.shape} and {result.shape}"
        )
    return np.any(original != result, axis=-1)


def count_unauthorized(original: np.ndarray, result: np.ndarray, mask: object) -> int:
    """Number of changed pixels that lie outside ``mask``."""
    changed = changed_mask(original, result)
    region = as_mask(mask, original.shape)
    return int(np.count_nonzero(changed & ~region))


def ensure_preserved(original: np.ndarray, result: np.ndarray, mask: object) -> None:
    """Raise ``PreservationError`` if any pixel outside ``mask`` changed."""
    unauthorized = count_unauthorized(original, result, mask)
    if unauthorized:
        raise PreservationError(
            f"{unauthorized} pixel(s) outside the authorized region differ from the original"
        )


def changed_regions(mask: np.ndarray) -> list[Box]:
    """Bounding boxes ``(x0, y0, x1, y1)`` of 8-connected regions, largest first.

    ``x1``/``y1`` are exclusive. For extremely fragmented masks a single
    overall bounding box is returned instead.
    """
    mask = as_mask(mask)
    if not mask.any():
        return []
    h, w = mask.shape
    padded = np.zeros((h, w + 2), dtype=np.int8)
    padded[:, 1:-1] = mask
    edges = np.diff(padded, axis=1)
    rows, starts = np.nonzero(edges == 1)
    _, ends = np.nonzero(edges == -1)  # exclusive; pairs up with starts in order
    n = len(starts)
    if n > _MAX_RUNS:
        ys, xs = np.nonzero(mask)
        return [(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)]

    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    row_index = np.searchsorted(rows, np.arange(h + 1)).tolist()
    s = starts.tolist()
    e = ends.tolist()
    for y in np.unique(rows).tolist():
        if y == 0:
            continue
        i, i_end = row_index[y - 1], row_index[y]
        j, j_end = row_index[y], row_index[y + 1]
        while i < i_end and j < j_end:
            if s[i] <= e[j] and s[j] <= e[i]:  # touching, diagonals included
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
            if e[i] < e[j]:
                i += 1
            else:
                j += 1

    r = rows.tolist()
    boxes: dict = {}
    for k in range(n):
        root = find(k)
        box = boxes.get(root)
        if box is None:
            boxes[root] = [s[k], r[k], e[k], r[k] + 1]
        else:
            box[0] = min(box[0], s[k])
            box[2] = max(box[2], e[k])
            box[1] = min(box[1], r[k])
            box[3] = max(box[3], r[k] + 1)
    out = [tuple(b) for b in boxes.values()]
    out.sort(key=lambda b: ((b[2] - b[0]) * (b[3] - b[1]), -b[1], -b[0]), reverse=True)
    return out


@dataclass(frozen=True)
class VerificationReport:
    """Numerical account of an edit.

    ``status`` is ``"success"`` when a mask was supplied and no pixel outside
    it changed, ``"failed"`` when one did, and ``"not_verified"`` when no mask
    was supplied to check against.
    """

    status: str
    preservation_verified: bool
    outside_mask_changed_pixels: int | None
    total_pixels: int
    total_changed_pixels: int
    changed_pixels_percent: float
    authorized_pixels: int | None
    authorized_region_percent: float | None
    authorized_coverage_percent: float | None
    changed_region_count: int
    changed_regions: list[Box] = field(default_factory=list)
    source_hash: str = ""
    result_hash: str = ""
    semantic_verification: str = "not_verified"
    reversible: str = "not_verified"

    def to_dict(self) -> dict:
        data = asdict(self)
        data["changed_regions"] = [list(b) for b in self.changed_regions]
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


def _percent(part: int, whole: int) -> float:
    return round(100.0 * part / whole, 4) if whole else 0.0


def verify(
    original: np.ndarray,
    result: np.ndarray,
    mask: object | None = None,
    *,
    max_regions: int = 32,
) -> VerificationReport:
    """Compare ``result`` with ``original`` and report exactly what changed."""
    changed = changed_mask(original, result)
    total = int(changed.size)
    n_changed = int(np.count_nonzero(changed))
    regions = changed_regions(changed)

    if mask is None:
        status, outside = "not_verified", None
        authorized = auth_percent = coverage = None
    else:
        region = as_mask(mask, original.shape)
        outside = int(np.count_nonzero(changed & ~region))
        authorized = int(np.count_nonzero(region))
        auth_percent = _percent(authorized, total)
        coverage = _percent(n_changed - outside, authorized)
        status = "success" if outside == 0 else "failed"

    return VerificationReport(
        status=status,
        preservation_verified=status == "success",
        outside_mask_changed_pixels=outside,
        total_pixels=total,
        total_changed_pixels=n_changed,
        changed_pixels_percent=_percent(n_changed, total),
        authorized_pixels=authorized,
        authorized_region_percent=auth_percent,
        authorized_coverage_percent=coverage,
        changed_region_count=len(regions),
        changed_regions=regions[:max_regions],
        source_hash=image_hash(original),
        result_hash=image_hash(result),
    )


def diff_image(
    original: np.ndarray,
    result: np.ndarray,
    mask: object | None = None,
    *,
    min_difference: int = 0,
) -> np.ndarray:
    """RGB visual diff: a dimmed greyscale original with changes highlighted.

    ``min_difference`` hides faint changes: only pixels differing by more than
    that many levels in some channel are highlighted. It affects the picture
    only, never the verification numbers.

    Changed pixels are green. If ``mask`` is given, changes outside it are red.
    """
    changed = changed_mask(original, result)
    if min_difference:
        if isinstance(min_difference, bool) or not 0 < int(min_difference) < 255:
            raise InvalidMaskError(
                f"min_difference must be between 0 and 254, got {min_difference!r}"
            )
        delta = np.abs(result.astype(np.int16) - original.astype(np.int16)).max(axis=-1)
        changed = delta > int(min_difference)
    rgb = original[..., :3].astype(np.uint16)
    grey = (rgb[..., 0] * 77 + rgb[..., 1] * 150 + rgb[..., 2] * 29) >> 8
    base = (grey // 3 + 24).astype(np.uint8)
    out = np.repeat(base[..., None], 3, axis=2)
    if mask is None:
        out[changed] = AUTHORIZED_COLOR
    else:
        region = as_mask(mask, original.shape)
        out[changed & region] = AUTHORIZED_COLOR
        out[changed & ~region] = UNAUTHORIZED_COLOR
    return out


def mask_overlay(image: np.ndarray, mask: object) -> np.ndarray:
    """RGB preview of ``image`` with the editable region tinted magenta."""
    image = validate_image(image)
    region = as_mask(mask, image.shape)
    out = image[..., :3].copy()
    tint = np.array(OVERLAY_COLOR, dtype=np.uint16)
    out[region] = ((out[region].astype(np.uint16) + tint) // 2).astype(np.uint8)
    return out
