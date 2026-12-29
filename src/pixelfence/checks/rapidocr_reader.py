"""RapidOCR (ONNX Runtime) as a text reader. Runs locally on the CPU.

The ``rapidocr-onnxruntime`` wheel ships its own small recognition models, so
nothing is downloaded when a check runs.
"""

from __future__ import annotations

import numpy as np

from .text import TextLine


class RapidOCRReader:
    name = "rapidocr"

    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR

        self._engine = RapidOCR()

    def read(self, image: np.ndarray) -> list[TextLine]:
        bgr = np.ascontiguousarray(image[..., 2::-1])
        found, _ = self._engine(bgr)
        lines = []
        for _box, text, score in found or []:
            lines.append(TextLine(text=str(text), confidence=float(score)))
        return lines


def create() -> RapidOCRReader:
    return RapidOCRReader()
