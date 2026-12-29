"""Text check: does the edited region read what it was supposed to?

The caller states the text they expect (and optionally text that must be
gone). An OCR engine reads the edited region of the fenced result and the two
are compared. This is the only thing checked: a pass means "an OCR engine
read the expected characters there", not that the edit looks right.

OCR output is text extracted from an image, so it is untrusted data. It is
compared and reported, never interpreted or executed.
"""

from __future__ import annotations

import importlib
import unicodedata
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from PIL import Image

from ..core.errors import PixelFenceError
from ..core.image import validate_image
from ..core.masks import as_mask

PADDING = 6  # pixels of context around the region, so glyph edges are not clipped
MIN_SIDE = 96  # small crops are enlarged; OCR models miss tiny text
MAX_UPSCALE = 4
MAX_REPORTED_CHARS = 500
MAX_EXPECTED_CHARS = 500


class TextCheckError(PixelFenceError):
    """The text check could not run (unknown or missing engine, bad input)."""


@dataclass(frozen=True)
class TextLine:
    text: str
    confidence: float | None = None


@runtime_checkable
class TextReader(Protocol):
    name: str

    def read(self, image: np.ndarray) -> list[TextLine]:
        """Return the text found in an RGB uint8 image, in reading order."""
        ...


_READERS: dict[str, str] = {
    "rapidocr": "pixelfence.checks.rapidocr_reader:create",
}


def available_readers() -> list[str]:
    return sorted(_READERS)


def get_reader(name: str = "rapidocr") -> TextReader:
    try:
        module_name, factory_name = _READERS[name].split(":")
    except KeyError:
        known = ", ".join(available_readers())
        raise TextCheckError(f"unknown OCR engine {name!r} (available: {known})") from None
    try:
        factory = getattr(importlib.import_module(module_name), factory_name)
    except ImportError as exc:
        raise TextCheckError(
            f"OCR engine {name!r} is not installed ({exc}). "
            'Install it with: pip install "pixelfence[ocr]"'
        ) from exc
    return factory()


def normalise(text: str) -> str:
    """Compatibility-normalise and drop all whitespace. Case is kept."""
    return "".join(unicodedata.normalize("NFKC", text).split())


def _wanted(value: object, what: str) -> str:
    if not isinstance(value, str) or not normalise(value):
        raise TextCheckError(f"{what} must be non-empty text")
    if len(value) > MAX_EXPECTED_CHARS:
        raise TextCheckError(f"{what} is longer than {MAX_EXPECTED_CHARS} characters")
    return value


def _crop(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, list[int], int]:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        raise TextCheckError("the region is empty; there is nothing to read")
    h, w = mask.shape
    x0, y0 = max(int(xs.min()) - PADDING, 0), max(int(ys.min()) - PADDING, 0)
    x1, y1 = min(int(xs.max()) + 1 + PADDING, w), min(int(ys.max()) + 1 + PADDING, h)
    crop = image[y0:y1, x0:x1, :3]
    scale = 1
    while min(crop.shape[:2]) * scale < MIN_SIDE and scale < MAX_UPSCALE:
        scale += 1
    if scale > 1:
        size = (crop.shape[1] * scale, crop.shape[0] * scale)
        crop = np.asarray(Image.fromarray(crop, "RGB").resize(size, Image.Resampling.LANCZOS))
    return np.ascontiguousarray(crop), [x0, y0, x1, y1], scale


def check_text(
    image: np.ndarray,
    mask: object,
    expected: str,
    reader: TextReader,
    *,
    absent: str | None = None,
) -> dict:
    """Read the region of ``image`` and compare it with ``expected``.

    Passes when ``expected`` appears in what was read, ignoring whitespace,
    and ``absent`` (if given) does not. ``status`` is ``"passed"``,
    ``"failed"`` or ``"unreadable"`` (the engine found no text at all).
    """
    image = validate_image(image)
    m = as_mask(mask, image.shape)
    expected = _wanted(expected, "the expected text")
    if absent is not None:
        absent = _wanted(absent, "the text that must be absent")
    crop, box, scale = _crop(image, m)

    lines = reader.read(crop)
    found = []
    for line in lines:
        if not isinstance(line, TextLine) or not isinstance(line.text, str):
            raise TextCheckError(f"OCR engine {reader.name!r} returned something that is not text")
        found.append(line)
    read = " ".join(line.text for line in found)
    compact = normalise(read)

    has_expected = normalise(expected) in compact
    has_absent = absent is not None and normalise(absent) in compact
    if not compact:
        status, why = "unreadable", "the OCR engine found no text in the region"
    elif has_expected and not has_absent:
        status, why = "passed", ""
    elif not has_expected:
        status, why = "failed", "the expected text was not read in the region"
    else:
        status, why = "failed", "text that should be gone was still read in the region"

    scores = [line.confidence for line in found if line.confidence is not None]
    return {
        "method": "ocr",
        "engine": reader.name,
        "status": status,
        "reason": why,
        "expected": expected,
        "must_be_absent": absent,
        "read": read[:MAX_REPORTED_CHARS],
        "lowest_confidence": round(float(min(scores)), 3) if scores else None,
        "region_read": box,
        "upscaled": scale,
        "comparison": "expected text contained in what was read; whitespace ignored, case kept",
    }


def semantic_status(text_check: dict) -> str:
    """The report's ``semantic_verification`` value for a text check."""
    return {"passed": "text_verified", "failed": "text_mismatch"}.get(
        text_check["status"], "not_verified"
    )


def verify_text(result, expected: str, reader: TextReader, *, absent: str | None = None) -> dict:
    """Run :func:`check_text` on a fenced edit and record it in its report.

    ``semantic_verification`` becomes ``"text_verified"`` only if the check
    ran and passed, ``"text_mismatch"`` if it ran and failed, and stays
    ``"not_verified"`` if the engine could not read the region.
    """
    info = check_text(result.image, result.patch.authorized_mask, expected, reader, absent=absent)
    result.patch.verification["text_check"] = info
    result.patch.verification["semantic_verification"] = semantic_status(info)
    return info
