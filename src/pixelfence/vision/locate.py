"""Suggest the region an edit should be allowed to change.

A vision model reads the instruction, looks at the image and proposes the
smallest box that contains everything that must change, or says the request
applies to the whole image. The box is a suggestion. Nothing here authorises
an edit: the caller decides whether to use the box.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.image import validate_image
from .base import VisionError, VisionModel, first_json

MAX_INSTRUCTION_CHARS = 1000
MAX_LABEL_CHARS = 80
LARGE_REGION_PERCENT = 60.0
NOTE = (
    "A suggestion from a vision model, not a guarantee. Check the box (for "
    "example with the preview) before relying on it."
)

MAX_TARGET_CHARS = 200

# Two questions work better than one: first what must change, in words, then
# where that thing is, in the plain "locate X" form grounding models know.
_WHAT_PROMPT = (
    'An image editor was asked: "{instruction}"\n'
    "What in the image must change to carry out that request? "
    "If the request applies to the image as a whole (overall colour, lighting, "
    'style, mood or size), answer {{"scope": "whole_image"}}. '
    'Otherwise answer {{"scope": "region", "target": "a short description of the '
    "one thing that must change, as it looks now; for an addition, the existing "
    'thing it is added to"}}. Answer with JSON only.'
)
_WHERE_PROMPT = (
    "Locate {target} in the image. Output its bounding box in JSON format as "
    '{{"bbox_2d": [x1, y1, x2, y2], "label": "..."}}.'
)


def _instruction(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise VisionError("an instruction is required")
    if len(value) > MAX_INSTRUCTION_CHARS:
        raise VisionError(f"the instruction is longer than {MAX_INSTRUCTION_CHARS} characters")
    return value.strip().replace('"', "'")


def _box(value, seen: tuple[int, int], size: tuple[int, int]) -> list[int] | None:
    """Map a model's box from the size it saw to image pixels, or None if unusable."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    numbers = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            return None
        numbers.append(float(item))
    sx, sy = size[0] / seen[0], size[1] / seen[1]
    x0, y0 = math.floor(numbers[0] * sx), math.floor(numbers[1] * sy)
    x1, y1 = math.ceil(numbers[2] * sx), math.ceil(numbers[3] * sy)
    x0, x1 = max(0, min(x0, size[0])), max(0, min(x1, size[0]))
    y0, y1 = max(0, min(y0, size[1])), max(0, min(y1, size[1]))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return [x0, y0, x1, y1]


def default_margin(box: list[int]) -> int:
    """Padding added around the model's box: models tend to hug the object."""
    return 8 + round(0.1 * min(box[2] - box[0], box[3] - box[1]))


def find_region(
    image: np.ndarray, instruction: str, model: VisionModel, *, margin: int | None = None
) -> dict:
    """Ask ``model`` where ``instruction`` should be applied to ``image``.

    Returns a report with ``scope``: ``"region"`` (with ``box`` as
    ``[x0, y0, x1, y1]`` in image pixels, far edges exclusive),
    ``"whole_image"`` (the request is not local; there is no box), or
    ``"not_found"`` (the answer was unusable).
    """
    image = validate_image(image)
    instruction = _instruction(instruction)
    if margin is not None and (isinstance(margin, bool) or not isinstance(margin, int)
                               or not 0 <= margin <= 512):
        raise VisionError(f"margin must be an integer from 0 to 512, got {margin!r}")
    height, width = image.shape[:2]
    rgb = image[..., :3]
    report = {"method": "vision_model", "model": model.name, "scope": "not_found", "note": NOTE}

    what = first_json(model.ask([rgb], _WHAT_PROMPT.format(instruction=instruction), 64).text)
    if not isinstance(what, dict):
        report["reason"] = "the model did not answer with JSON"
        return report
    if what.get("scope") == "whole_image":
        report["scope"] = "whole_image"
        report["reason"] = "the model read this as a change to the whole image"
        return report
    target = what.get("target")
    if not isinstance(target, str) or not target.strip():
        report["reason"] = "the model did not say what must change"
        return report
    # The description goes back into a prompt, so it is cut short and stripped
    # of line breaks and quotes. It is never used for anything else.
    target = " ".join(target.split())[:MAX_TARGET_CHARS].replace('"', "'")
    report["target"] = target

    answer = model.ask([rgb], _WHERE_PROMPT.format(target=target), 64)
    data = first_json(answer.text)
    if isinstance(data, list) and data:
        data = data[0]
    if not isinstance(data, dict):
        report["reason"] = "the model could not find that in the image"
        return report
    if not answer.seen_sizes:
        report["reason"] = "the model did not say at what size it saw the image"
        return report
    model_box = _box(data.get("bbox_2d"), answer.seen_sizes[0], (width, height))
    if model_box is None:
        report["reason"] = "the model did not give a usable box"
        return report

    pad = default_margin(model_box) if margin is None else margin
    box = [
        max(model_box[0] - pad, 0),
        max(model_box[1] - pad, 0),
        min(model_box[2] + pad, width),
        min(model_box[3] + pad, height),
    ]
    coverage = 100.0 * (box[2] - box[0]) * (box[3] - box[1]) / (width * height)
    label = data.get("label")
    report.update(
        scope="region",
        box=box,
        model_box=model_box,
        margin=pad,
        label=label[:MAX_LABEL_CHARS] if isinstance(label, str) else None,
        coverage_percent=round(coverage, 2),
    )
    if coverage > LARGE_REGION_PERCENT:
        report["warning"] = (
            f"the suggested box covers {coverage:.0f}% of the image, so fencing it "
            "protects little"
        )
    return report
