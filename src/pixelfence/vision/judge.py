"""A vision model's opinion on whether an edit was made.

The model is shown the original and the fenced result (cropped around the
edited region when that is small) and asked whether the instruction was
carried out. Its answer is recorded as ``model_judgement``.

This is an opinion, not verification. Vision models miss small details and
tend to agree. The report's ``semantic_verification`` therefore becomes
``"model_judged_correct"`` or ``"model_judged_incorrect"``, never "verified",
and an OCR text check, when one ran, keeps priority.
"""

from __future__ import annotations

import numpy as np

from ..core.image import validate_image
from ..core.masks import as_mask
from .base import VisionError, VisionModel, first_json
from .locate import _instruction

MAX_REASON_CHARS = 300
CONTEXT = 0.5  # the crop extends this fraction of the region's size on each side
FULL_IMAGE_PERCENT = 40.0  # regions larger than this are judged on the full image
NOTE = "An opinion from a vision model, not verification. Look at the image."

_PROMPT = (
    "The first image is the original and the second is an edited version of it. "
    'The requested edit was: "{instruction}"\n'
    "Compare the two images carefully. Was the requested edit made, and made "
    'correctly? Answer with JSON only: {{"verdict": "yes" or "no", '
    '"reason": "one short sentence"}}.'
)


def _view(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        raise VisionError("the region is empty; there is nothing to judge")
    h, w = mask.shape
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    if 100.0 * (x1 - x0) * (y1 - y0) / (w * h) > FULL_IMAGE_PERCENT:
        return 0, 0, w, h
    px, py = round(CONTEXT * (x1 - x0)) + 16, round(CONTEXT * (y1 - y0)) + 16
    return max(x0 - px, 0), max(y0 - py, 0), min(x1 + px, w), min(y1 + py, h)


def judge_edit(
    original: np.ndarray, edited: np.ndarray, mask: object, instruction: str, model: VisionModel
) -> dict:
    """Ask ``model`` whether ``edited`` carries out ``instruction``.

    ``verdict`` is ``"yes"``, ``"no"`` or ``"unclear"`` (the answer could not
    be read as either).
    """
    original = validate_image(original)
    edited = validate_image(edited)
    if original.shape[:2] != edited.shape[:2]:
        raise VisionError("the two images are not the same size")
    mask = as_mask(mask, original.shape)
    instruction = _instruction(instruction)
    x0, y0, x1, y1 = _view(mask)
    answer = model.ask(
        [
            np.ascontiguousarray(original[y0:y1, x0:x1, :3]),
            np.ascontiguousarray(edited[y0:y1, x0:x1, :3]),
        ],
        _PROMPT.format(instruction=instruction),
        96,
    )
    data = first_json(answer.text)
    verdict, reason = "unclear", None
    if isinstance(data, dict):
        said = data.get("verdict")
        if isinstance(data.get("reason"), str):
            reason = data["reason"][:MAX_REASON_CHARS]
    else:
        said = answer.text  # the model sometimes answers with the bare word
    if isinstance(said, str) and said.strip().strip(".").lower() in ("yes", "no"):
        verdict = said.strip().strip(".").lower()
    return {
        "method": "vision_model",
        "model": model.name,
        "verdict": verdict,
        "reason": reason,
        "compared_area": [x0, y0, x1, y1],
        "note": NOTE,
    }


def record_judgement(result, instruction: str, model: VisionModel) -> dict:
    """Run :func:`judge_edit` on a fenced edit and record it in its report."""
    info = judge_edit(
        result.original, result.image, result.patch.authorized_mask, instruction, model
    )
    report = result.patch.verification
    report["model_judgement"] = info
    # An OCR text check is stronger evidence than a model's opinion.
    if report.get("semantic_verification", "not_verified") == "not_verified":
        report["semantic_verification"] = {
            "yes": "model_judged_correct",
            "no": "model_judged_incorrect",
        }.get(info["verdict"], "not_verified")
    return info
