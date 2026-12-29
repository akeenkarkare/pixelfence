"""High-level entry point: lock a candidate edit to an authorized region."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .core import seam, spill
from .core.compositor import composite
from .core.image import ImageSource, load_image, save_png
from .core.masks import as_mask, load_mask
from .core.patch import ImagePatch, create_patch
from .core.verification import diff_image

MaskSource = str | os.PathLike[str] | np.ndarray
PathLike = str | os.PathLike[str]


@dataclass(eq=False)
class EditResult:
    """The outcome of a pixel-locked edit."""

    image: np.ndarray
    original: np.ndarray
    patch: ImagePatch
    #: The region plus any cut-off changes. A suggestion only: it was not used.
    proposed_mask: np.ndarray | None = None

    @property
    def report(self) -> dict:
        """Verification report for this edit, including the seam estimate."""
        return self.patch.verification

    def save(self, path: PathLike) -> Path:
        """Write the edited image as a lossless PNG."""
        return save_png(self.image, path)

    def save_diff(self, path: PathLike) -> Path:
        """Write a visual diff highlighting every changed pixel."""
        return save_png(diff_image(self.original, self.image, self.patch.authorized_mask), path)

    def save_proposed_mask(self, path: PathLike) -> Path:
        """Write the proposed larger region as a mask PNG (white = editable)."""
        if self.proposed_mask is None:
            raise ValueError("this result has no proposed region")
        mask = self.proposed_mask.astype(np.uint8) * 255
        return save_png(np.dstack([mask, mask, mask]), path)

    def save_patch(self, path: PathLike) -> Path:
        """Write the reversible patch for this edit."""
        self.patch.save(path)
        return Path(path)


def lock_with_proposal(
    original: np.ndarray,
    candidate: np.ndarray,
    mask: np.ndarray,
    *,
    protected: np.ndarray | None = None,
    feather: int = 0,
    match_color: bool = False,
    min_change: int = 0,
    instruction: str = "",
    method: str = "external",
    provider: dict | None = None,
) -> tuple[np.ndarray, ImagePatch, np.ndarray]:
    """Lock ``candidate`` to ``mask`` on already-loaded arrays.

    The one code path every interface uses. Returns ``(locked_image, patch,
    proposed_mask)``. The patch's verification report carries a ``seam``
    estimate, a ``spill`` report on clear changes the region cut off, and, when
    ``match_color`` is on, the ``color_offset_removed`` from the candidate.
    ``min_change`` (after colour matching) keeps only pixels that differ from
    the original by more than that many levels.

    ``proposed_mask`` is only a suggestion for a second attempt. The image
    returned here was locked to ``mask`` exactly. ``protected`` is only used
    to keep the proposal off pixels that must never change.
    """
    spill_info, proposed = spill.detect_spill(original, candidate, mask, protected=protected)
    offset = None
    if match_color:
        candidate, offset = seam.match_color(original, candidate, mask)
    if min_change:
        candidate = seam.keep_significant(original, candidate, mask, min_change)
    seam_info = seam.seam_report(original, candidate, mask)
    image = composite(original, candidate, mask, feather=feather)
    patch = create_patch(
        original, image, mask, instruction=instruction, method=method, provider=provider
    )
    patch.verification["seam"] = seam_info
    patch.verification["spill"] = spill_info
    if offset is not None:
        patch.verification["color_offset_removed"] = offset
    if min_change:
        patch.verification["min_change"] = int(min_change)
    return image, patch, proposed


def lock_arrays(
    original: np.ndarray, candidate: np.ndarray, mask: np.ndarray, **options
) -> tuple[np.ndarray, ImagePatch]:
    """:func:`lock_with_proposal` without the proposed region."""
    image, patch, _ = lock_with_proposal(original, candidate, mask, **options)
    return image, patch


def lock_edit(
    original: ImageSource,
    candidate: ImageSource,
    mask: MaskSource,
    *,
    protected: MaskSource | None = None,
    feather: int = 0,
    match_color: bool = False,
    min_change: int = 0,
    mask_threshold: int | None = None,
    instruction: str = "",
    method: str = "external",
    provider: dict | None = None,
) -> EditResult:
    """Keep ``candidate`` inside ``mask`` and the untouched ``original`` elsewhere.

    ``candidate`` can come from anywhere: an image model, an inpainting tool or
    a manual edit. Whatever it changed outside ``mask`` is discarded, and the
    result is verified before it is returned.

    ``match_color`` removes colour drift from the candidate before locking, so
    the region is less likely to show as a patch. ``min_change`` keeps only
    pixels the candidate changed by more than that many levels (0-254) and
    restores the rest of the region from the original, which removes grain.
    ``feather`` blends the edit in over that many pixels, inside the mask only.
    """
    original_array = load_image(original)
    candidate_array = load_image(candidate)

    def resolve(source: MaskSource) -> np.ndarray:
        if isinstance(source, np.ndarray):
            return as_mask(source, original_array.shape)
        return load_mask(source, shape=original_array.shape, threshold=mask_threshold)

    region = resolve(mask)
    locked_pixels = None
    if protected is not None:
        locked_pixels = resolve(protected)
        region = region & ~locked_pixels

    image, patch, proposed = lock_with_proposal(
        original_array,
        candidate_array,
        region,
        protected=locked_pixels,
        feather=feather,
        match_color=match_color,
        min_change=min_change,
        instruction=instruction,
        method=method,
        provider=provider,
    )
    image.flags.writeable = False
    return EditResult(image=image, original=original_array, patch=patch, proposed_mask=proposed)
