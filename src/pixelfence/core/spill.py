"""Spill: clear changes the candidate made that the region cut off or left out.

A fence keeps an edit inside its region, but the region can be too small. A
new word may be wider than the old one, or the edit may come with something
that belongs to it elsewhere: a shadow, a reflection, a matching label. The
fence discards all of that, which is safe but can leave half an edit.

This module looks at what was discarded and sorts it into:

- ``cut_off``: a clear change that continues straight across the region's
  edge. The region is very likely too small.
- ``detached``: a clear change somewhere else. It may be something the edit
  depends on, or the model simply altered something it should not have.

It then *proposes* a larger region. Nothing here ever enlarges the region
that is actually used: accepting a proposal means running the lock again with
it, which is the caller's decision.

All of this is a heuristic over pixel differences. It does not know what the
changes mean and it is not part of the preservation guarantee.
"""

from __future__ import annotations

import numpy as np

from .masks import _check_radius, as_mask, dilate, erode
from .seam import SUBSTANTIAL_DIFF, _inputs
from .verification import changed_regions

DEFAULT_MIN_PIXELS = 12
DEFAULT_MARGIN = 4
DEFAULT_GAP = 8  # strokes of one glyph or object are rarely further apart
MAX_REPORTED = 8
_MAX_GROW_STEPS = 4096


def _bbox(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _clear_changes(original: np.ndarray, candidate: np.ndarray, outside: np.ndarray, threshold: int):
    """Pixels that clearly changed, after removing uniform drift and specks."""
    diff = candidate[..., :3].astype(np.int16) - original[..., :3].astype(np.int16)
    if outside.any():
        # Outside the region nothing was meant to change, so the median
        # difference there is whole-image colour drift, not an edit.
        diff = diff - np.rint(np.median(diff[outside], axis=0)).astype(np.int16)
    clear = np.abs(diff).max(axis=-1) > threshold
    # Opening: drop specks smaller than 3x3, which is resampling noise and grain.
    return dilate(erode(clear, 1), 1) & clear


def _grow_within(seed: np.ndarray, allowed: np.ndarray) -> tuple[np.ndarray, bool]:
    """Everything in ``allowed`` connected to ``seed``. Returns (mask, complete)."""
    current = seed & allowed
    for _ in range(_MAX_GROW_STEPS):
        grown = dilate(current, 1) & allowed
        if np.array_equal(grown, current):
            return current, True
        current = grown
    return current, False


def detect_spill(
    original: np.ndarray,
    candidate: np.ndarray,
    mask: object,
    *,
    protected: object | None = None,
    threshold: int = SUBSTANTIAL_DIFF,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    margin: int = DEFAULT_MARGIN,
    gap: int = DEFAULT_GAP,
    include_detached: bool = False,
) -> tuple[dict, np.ndarray]:
    """Report clear candidate changes outside ``mask`` and propose a region.

    Returns ``(report, proposed_mask)``. ``proposed_mask`` is ``mask`` plus the
    cut-off changes (and the detached ones with ``include_detached``), grown by
    ``margin`` pixels and never touching ``protected``. When nothing spilled it
    equals ``mask``. Clear changes within ``gap`` pixels of each other are
    treated as one change, so the separate strokes of a letter stay together.
    """
    original, candidate, m = _inputs(original, candidate, mask)
    margin = _check_radius(margin)
    outside = ~m
    locked = np.zeros_like(m)
    if protected is not None:
        locked = as_mask(protected, original.shape)

    clear = _clear_changes(original, candidate, outside, threshold)
    clear_outside = clear & outside

    # A change is cut off if it sits right against clear change inside the
    # region; follow it outward as far as it stays connected.
    reach = _check_radius(gap) // 2
    seed = clear_outside & dilate(clear & m, 1)
    joined, complete = _grow_within(seed, dilate(clear_outside, reach) & outside)
    cut_off = clear_outside & dilate(joined, reach) if seed.any() else seed
    detached = clear_outside & ~cut_off

    def regions(part: np.ndarray, kind: str, reason: str, proposed: bool) -> tuple[list, np.ndarray]:
        kept = np.zeros_like(part)
        found = []
        for x0, y0, x1, y1 in changed_regions(part):
            pixels = int(np.count_nonzero(part[y0:y1, x0:x1]))
            if pixels < min_pixels:
                continue
            kept[y0:y1, x0:x1] |= part[y0:y1, x0:x1]
            blocked = bool(locked[y0:y1, x0:x1].any())
            found.append(
                {
                    "kind": kind,
                    "box": [x0, y0, x1, y1],
                    "pixels": pixels,
                    "reason": reason,
                    "in_proposal": proposed and not blocked,
                    "overlaps_protected": blocked,
                }
            )
        found.sort(key=lambda r: r["pixels"], reverse=True)
        return found, kept

    cut_regions, cut_kept = regions(
        cut_off,
        "cut_off",
        "a clear change continues across the region's edge here; the region is "
        "probably too small for the edit",
        True,
    )
    detached_regions, detached_kept = regions(
        detached,
        "detached",
        "the model clearly changed this area, away from the region; it was discarded. "
        "It may belong to the edit (a shadow, a reflection, a matching label) or be "
        "an unwanted change",
        include_detached,
    )

    extra = cut_kept | detached_kept if include_detached else cut_kept
    proposed_mask = m.copy()
    if extra.any():
        proposed_mask = m | (dilate(extra, margin) & ~locked)

    added = int(np.count_nonzero(proposed_mask & ~m))
    if cut_regions:
        status = "cut_off"
        advice = (
            "The edit continues past the region and was cut at its edge. Look at the "
            "raw candidate; if that part belongs to the edit, lock again with the "
            "proposed region. PixelFence has not enlarged the region."
        )
    elif detached_regions:
        status = "detached_changes"
        advice = (
            "The model clearly changed areas away from the region; they were discarded. "
            "If one belongs to the edit, add it to the region and lock again."
        )
    else:
        status = "contained"
        advice = ""

    report = {
        "status": status,
        "threshold": int(threshold),
        "cut_off_pixels": int(np.count_nonzero(cut_kept)),
        "detached_pixels": int(np.count_nonzero(detached_kept)),
        "dependencies": (cut_regions + detached_regions)[:MAX_REPORTED],
        "dependencies_total": len(cut_regions) + len(detached_regions),
        "search_complete": complete,
        "proposal": {
            "applied": False,
            "bbox": _bbox(proposed_mask),
            "added_pixels": added,
            "margin": int(margin),
            "includes_detached": bool(include_detached),
        },
        "advice": advice,
    }
    return report, proposed_mask
