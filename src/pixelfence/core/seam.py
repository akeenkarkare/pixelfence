"""Seams: estimating and reducing the visible edge of a locked edit.

Pixel-locking guarantees nothing outside the region changes. It cannot stop
the edit from looking pasted in: if the candidate's colours drifted, the
region shows as a patch. This module measures that risk and offers one
deterministic remedy, colour matching.

Everything here is a heuristic about appearance. None of it weakens or is
part of the pixel-preservation guarantee.
"""

from __future__ import annotations

import numpy as np

from .errors import DimensionMismatchError, InvalidMaskError
from .image import validate_image
from .masks import _check_radius, as_mask, dilate, erode

SUBSTANTIAL_DIFF = 24  # levels (of 255) beyond which a pixel clearly changed
DEFAULT_BAND = 8
MIN_CALM_SHARE = 0.25  # of the surrounding band that must be unedited to measure drift


def _inputs(original: np.ndarray, candidate: np.ndarray, mask: object):
    original = validate_image(original)
    candidate = validate_image(candidate)
    if original.shape != candidate.shape:
        raise DimensionMismatchError(
            f"candidate has shape {candidate.shape} but the original has shape "
            f"{original.shape}; PixelFence does not resize or convert images"
        )
    return original, candidate, as_mask(mask, original.shape)


def edge_ring(mask: object) -> np.ndarray:
    """The mask's outermost pixels. The image border is not an edge."""
    m = as_mask(mask)
    return m & ~erode(m, 1)


def outer_band(mask: object, width: int = DEFAULT_BAND) -> np.ndarray:
    """Pixels within ``width`` of the mask but outside it."""
    m = as_mask(mask)
    return dilate(m, _check_radius(width)) & ~m


def estimate_color_offset(
    original: np.ndarray, candidate: np.ndarray, mask: object, *, band: int = DEFAULT_BAND
) -> list[int]:
    """Per-channel colour drift of the candidate, measured just outside the mask.

    Outside the mask the content is supposed to be the same in both images, so
    the median difference there is drift rather than edit. Alpha is never
    corrected. Surrounding pixels that clearly changed are edits, not drift, and
    are left out. Returns zeros if the mask leaves no surrounding pixels or too
    few of them are unedited to measure drift from.
    """
    original, candidate, m = _inputs(original, candidate, mask)
    channels = original.shape[2]
    around = outer_band(m, band)
    if not around.any():
        return [0] * channels
    diff = candidate[around].astype(np.int16) - original[around].astype(np.int16)
    # Drift is a small, even shift. A pixel that changed a lot was edited (the
    # model changed something next to the region), and counting it would turn
    # the edit's own colour into a cast over the whole region.
    calm = np.abs(diff[:, :3]).max(axis=1) <= SUBSTANTIAL_DIFF
    if calm.sum() < max(1, MIN_CALM_SHARE * len(diff)):
        return [0] * channels
    offset = np.rint(np.median(diff[calm], axis=0)).astype(int)
    if channels == 4:
        offset[3] = 0
    return [int(v) for v in offset]


def match_color(
    original: np.ndarray, candidate: np.ndarray, mask: object, *, band: int = DEFAULT_BAND
) -> tuple[np.ndarray, list[int]]:
    """Remove the candidate's colour drift inside the mask.

    Returns ``(corrected_candidate, offset_removed)``. Only pixels inside the
    mask are altered, and the result still goes through the compositor.
    """
    original, candidate, m = _inputs(original, candidate, mask)
    offset = estimate_color_offset(original, candidate, m, band=band)
    if not any(offset):
        return candidate, offset
    corrected = candidate.copy()
    shifted = candidate[m].astype(np.int16) - np.array(offset, dtype=np.int16)
    corrected[m] = np.clip(shifted, 0, 255).astype(np.uint8)
    return corrected, offset


def keep_significant(
    original: np.ndarray,
    candidate: np.ndarray,
    mask: object,
    threshold: int,
    *,
    grow: int = 1,
) -> np.ndarray:
    """Drop the candidate's faint changes, keeping only what clearly changed.

    Returns a new candidate that equals the original everywhere except where,
    inside the mask, the candidate differs from the original by more than
    ``threshold`` levels in some channel. Those pixels are grown by ``grow``
    so the soft edges of the edit come along with it. This removes noise and
    grain that a model adds across a region it was only meant to edit part of.
    """
    original, candidate, m = _inputs(original, candidate, mask)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, np.integer)):
        raise InvalidMaskError(f"min_change must be an integer, got {threshold!r}")
    if not 1 <= threshold <= 254:
        raise InvalidMaskError(f"min_change must be between 0 and 254, got {threshold}")
    diff = np.abs(candidate.astype(np.int16) - original.astype(np.int16)).max(axis=-1)
    significant = dilate((diff > threshold) & m, _check_radius(grow)) & m
    kept = original.copy()
    kept[significant] = candidate[significant]
    return kept


def seam_report(original: np.ndarray, candidate: np.ndarray, mask: object) -> dict:
    """Estimate how likely the region's edge is to be visible after locking.

    ``edge_color_shift`` is the systematic colour difference between candidate
    and original on the mask's edge pixels (noise averages out of it).
    ``edge_changed_percent`` is how much of the edge changed substantially,
    which suggests the region cuts through the edited content.
    """
    original, candidate, m = _inputs(original, candidate, mask)
    ring = edge_ring(m)
    count = int(np.count_nonzero(ring))
    if count == 0:
        return {
            "edge_pixels": 0,
            "edge_color_shift": 0.0,
            "edge_changed_percent": 0.0,
            "risk": "low",
            "advice": [],
        }
    diff = candidate[ring].astype(np.int16) - original[ring].astype(np.int16)
    shift = float(np.abs(np.median(diff[:, :3], axis=0)).max())
    changed = 100.0 * float(np.mean(np.abs(diff).max(axis=1) > SUBSTANTIAL_DIFF))

    if shift >= 3 or changed >= 25:
        risk = "high"
    elif shift >= 1.5 or changed >= 5:
        risk = "medium"
    else:
        risk = "low"

    advice = []
    if shift >= 1.5:
        advice.append(
            f"The candidate's colours are shifted by about {shift:g} levels at the region "
            "edge, which tends to leave a visible patch. Lock again with match_color "
            "enabled; add feather if a faint edge remains."
        )
    if changed >= 5:
        advice.append(
            f"{changed:.0f}% of the region's edge pixels changed substantially, so the "
            "region probably cuts through the edited content. Enlarge the region so it "
            "contains the whole change with a few pixels of margin."
        )
    return {
        "edge_pixels": count,
        "edge_color_shift": round(shift, 2),
        "edge_changed_percent": round(changed, 2),
        "risk": risk,
        "advice": advice,
    }
