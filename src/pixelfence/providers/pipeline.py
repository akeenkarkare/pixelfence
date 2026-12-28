"""Ask a provider for an edit, then fence it."""

from __future__ import annotations

import numpy as np
from PIL import Image

from ..core.errors import DimensionMismatchError
from ..core.image import validate_image
from ..core.masks import as_mask
from ..editor import EditResult, lock_arrays
from .base import Candidate, EditProvider, ProviderError


def _fit_candidate(
    original: np.ndarray, candidate: Candidate, resize_candidate: bool
) -> tuple[np.ndarray, dict]:
    """Validate a provider's output and bring it to the original's layout."""
    image = candidate.image
    if not isinstance(image, np.ndarray):
        raise ProviderError(f"provider {candidate.provider!r} did not return an image array")
    image = validate_image(image)
    notes: dict = {}
    if image.shape[:2] != original.shape[:2]:
        returned = [int(image.shape[1]), int(image.shape[0])]
        wanted = [int(original.shape[1]), int(original.shape[0])]
        if not resize_candidate:
            raise DimensionMismatchError(
                f"the model returned {returned[0]}x{returned[1]} but the original is "
                f"{wanted[0]}x{wanted[1]}. Nothing is resized unless you ask: pass "
                "resize_candidate=True (--resize-candidate) to scale the model's output "
                "back to the original size before fencing."
            )
        mode = "RGBA" if image.shape[2] == 4 else "RGB"
        resized = Image.fromarray(image, mode).resize(tuple(wanted), Image.Resampling.LANCZOS)
        image = np.asarray(resized)
        notes["candidate_resized_from"] = returned
    # Providers work in RGB. Transparency is never theirs to change.
    if original.shape[2] == 4:
        image = np.dstack([image[..., :3], original[..., 3]])
    else:
        image = image[..., :3]
    return np.ascontiguousarray(image), notes


def generate_and_lock(
    original: np.ndarray,
    instruction: str,
    mask: np.ndarray,
    provider: EditProvider,
    *,
    resize_candidate: bool = False,
    feather: int = 0,
    match_color: bool = False,
    min_change: int = 0,
) -> tuple[EditResult, np.ndarray]:
    """Have ``provider`` make the edit, then keep it inside ``mask``.

    Returns the fenced result and the provider's raw candidate (after any
    requested resize), so the caller can see what the model did on its own.
    The model's output is treated as untrusted data: it is validated, never
    executed, and cannot affect pixels outside ``mask``.
    """
    original = validate_image(original)
    mask = as_mask(mask, original.shape)
    if not instruction.strip():
        raise ProviderError("an instruction is required")
    candidate = provider.edit(original[..., :3], instruction, mask)
    image, notes = _fit_candidate(original, candidate, resize_candidate)
    info = {"name": candidate.provider, "model": candidate.model, **candidate.details, **notes}
    locked, patch = lock_arrays(
        original,
        image,
        mask,
        feather=feather,
        match_color=match_color,
        min_change=min_change,
        instruction=instruction,
        method="provider",
        provider=info,
    )
    patch.verification["provider"] = info
    return EditResult(image=locked, original=original, patch=patch), image
