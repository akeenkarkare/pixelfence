"""Vision-language models that can look at an image and answer a question.

PixelFence uses one for two optional jobs: suggesting where an edit should go
(:mod:`pixelfence.vision.locate`) and giving an opinion on whether an edit was
made (:mod:`pixelfence.vision.judge`). Both are opinions from a model. They
are reported as such and are never called verification.

Whatever a model answers is untrusted data. It is parsed as JSON, checked
against a small fixed shape, and never executed or followed.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from ..core.errors import PixelFenceError

MAX_ANSWER_CHARS = 4000


class VisionError(PixelFenceError):
    """The vision model could not run (unknown, not installed, files missing)."""


@dataclass(frozen=True)
class Answer:
    text: str
    #: (width, height) at which the model saw each image, in the order given.
    #: Coordinates in ``text`` refer to these sizes.
    seen_sizes: tuple[tuple[int, int], ...]


@runtime_checkable
class VisionModel(Protocol):
    name: str

    def ask(self, images: list[np.ndarray], question: str, max_tokens: int = 96) -> Answer:
        """Answer ``question`` about RGB uint8 ``images``."""
        ...


_MODELS: dict[str, str] = {
    "qwen-local": "pixelfence.vision.qwen_vl:create",
}


def available_vision_models() -> list[str]:
    return sorted(_MODELS)


def get_vision_model(name: str = "qwen-local", **options) -> VisionModel:
    try:
        module_name, factory_name = _MODELS[name].split(":")
    except KeyError:
        known = ", ".join(available_vision_models())
        raise VisionError(f"unknown vision model {name!r} (available: {known})") from None
    try:
        factory = getattr(importlib.import_module(module_name), factory_name)
    except ImportError as exc:
        raise VisionError(f"vision model {name!r} is not installed ({exc})") from exc
    return factory(**options)


def first_json(text: str):
    """The first JSON object or array in a model's answer, or None.

    Models wrap JSON in prose and code fences. This only ever calls
    ``json.loads``; nothing in the answer is evaluated.
    """
    if not isinstance(text, str):
        return None
    text = text[:MAX_ANSWER_CHARS]
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char in "{[":
            try:
                value, _end = decoder.raw_decode(text[start:])
            except ValueError:
                continue
            return value
    return None


def release(thing) -> None:
    """Ask a model or provider to free its GPU memory, if it knows how."""
    free = getattr(thing, "release", None)
    if callable(free):
        free()
