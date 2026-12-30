"""Ask a provider for an edit, then fence it."""

from __future__ import annotations

import numpy as np
from PIL import Image

from ..checks.text import TextReader, verify_text
from ..core.errors import DimensionMismatchError
from ..core.image import validate_image
from ..core.masks import as_mask
from ..editor import EditResult, lock_with_proposal
from ..vision.base import VisionModel, release
from ..vision.judge import record_judgement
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
    attempts: int = 1,
    expect_text: str | None = None,
    expect_absent: str | None = None,
    text_reader: TextReader | None = None,
    judge_model: VisionModel | None = None,
) -> tuple[EditResult, np.ndarray]:
    """Have ``provider`` make the edit, then keep it inside ``mask``.

    With ``attempts`` above 1, a candidate whose edit is cut off by the region
    (see :mod:`pixelfence.core.spill`) is retried, with the provider's ``seed``
    moved on by one each time if it has one. The attempt with the least cut-off
    change is kept and every attempt is listed in the report. The region is
    never enlarged; a larger one is only proposed.

    With ``expect_text`` (and a ``text_reader``), the edited region of each
    fenced attempt is read by OCR and an attempt that does not read as
    expected is also retried. If no attempt passes, the best one is still
    returned and its report says the text did not match.

    With ``judge_model``, a vision model is shown the original and each fenced
    attempt and asked whether the instruction was carried out. An attempt it
    judges incorrect is retried too. Its answer is an opinion and is recorded
    as one (see :mod:`pixelfence.vision.judge`).

    Returns the fenced result and the provider's raw candidate (after any
    requested resize), so the caller can see what the model did on its own.
    The model's output is treated as untrusted data: it is validated, never
    executed, and cannot affect pixels outside ``mask``.
    """
    original = validate_image(original)
    mask = as_mask(mask, original.shape)
    if not instruction.strip():
        raise ProviderError("an instruction is required")
    if expect_text is not None and text_reader is None:
        raise ProviderError("expect_text needs a text_reader (see pixelfence.checks.get_reader)")
    if isinstance(attempts, bool) or not isinstance(attempts, int) or not 1 <= attempts <= 8:
        raise ProviderError(f"attempts must be an integer from 1 to 8, got {attempts!r}")

    first_seed = getattr(provider, "seed", None)
    seeded = isinstance(first_seed, int) and not isinstance(first_seed, bool)
    tried = []
    best = None
    try:
        for attempt in range(attempts):
            if seeded:
                provider.seed = first_seed + attempt
            release(judge_model)  # the two models may not fit in memory together
            candidate = provider.edit(original[..., :3], instruction, mask)
            image, notes = _fit_candidate(original, candidate, resize_candidate)
            info = {
                "name": candidate.provider,
                "model": candidate.model,
                **candidate.details,
                **notes,
            }
            locked, patch, proposed = lock_with_proposal(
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
            result = EditResult(
                image=locked, original=original, patch=patch, proposed_mask=proposed
            )
            cut_off = patch.verification["spill"]["cut_off_pixels"]
            record = {"attempt": attempt + 1, "cut_off_pixels": cut_off}
            if seeded:
                record["seed"] = first_seed + attempt
            text_ok = True
            if expect_text is not None:
                check = verify_text(result, expect_text, text_reader, absent=expect_absent)
                text_ok = check["status"] == "passed"
                record["text_check"] = check["status"]
                record["text_read"] = check["read"]
            judged_ok = True
            if judge_model is not None:
                release(provider)
                opinion = record_judgement(result, instruction, judge_model)
                judged_ok = opinion["verdict"] != "no"
                record["model_judgement"] = opinion["verdict"]
            tried.append(record)
            score = (not text_ok, not judged_ok, cut_off)
            if best is None or score < best[0]:
                best = (score, attempt + 1, result, image)
            if score == (False, False, 0):
                break
    finally:
        if seeded:
            provider.seed = first_seed
    _, chosen, result, image = best
    result.patch.verification["attempts"] = {"allowed": attempts, "chosen": chosen, "tried": tried}
    return result, image
