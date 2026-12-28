"""The pixel-locking compositor.

Given an original image ``I``, a candidate edit ``G`` and a boolean mask ``M``,
the output ``O`` satisfies::

    O[p] = G[p]   where M[p] is True
    O[p] = I[p]   where M[p] is False

This is done by direct masked assignment on integers, never by floating-point
blending of the whole image, and the result is checked at run time before it
is returned.
"""

from __future__ import annotations

import numpy as np

from .errors import DimensionMismatchError
from .image import validate_image
from .masks import _check_radius, as_mask, feather_weights
from .verification import ensure_preserved


def composite(
    original: np.ndarray,
    candidate: np.ndarray,
    mask: object,
    *,
    protected: object | None = None,
    feather: int = 0,
) -> np.ndarray:
    """Take ``candidate`` inside ``mask`` and ``original`` everywhere else.

    ``protected`` pixels are removed from the mask and can never change.
    ``feather`` blends the candidate in over that many pixels, entirely inside
    the mask; edge pixels of the mask get the smallest candidate weight.

    Raises instead of resizing if the shapes differ, and raises
    ``PreservationError`` if any pixel outside the final mask differs from the
    original.
    """
    original = validate_image(original)
    candidate = validate_image(candidate)
    if original.shape != candidate.shape:
        raise DimensionMismatchError(
            f"candidate has shape {candidate.shape} but the original has shape "
            f"{original.shape}; PixelFence does not resize or convert images"
        )
    region = as_mask(mask, original.shape)
    if protected is not None:
        region = region & ~as_mask(protected, original.shape)
    feather = _check_radius(feather)

    output = original.copy()
    if feather == 0:
        output[region] = candidate[region]
    else:
        depth, denominator = feather_weights(region, feather)
        weight = depth[region].astype(np.uint32)[:, None]
        base = original[region].astype(np.uint32)
        edit = candidate[region].astype(np.uint32)
        blended = (base * (denominator - weight) + edit * weight + denominator // 2) // denominator
        output[region] = blended.astype(np.uint8)

    ensure_preserved(original, output, region)
    return output
