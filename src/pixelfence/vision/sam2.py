"""Object outlines from a local Segment Anything 2.1 model.

Uses ``facebook/sam2.1-hiera-small`` (Apache 2.0, about 184 MB) from the
Hugging Face cache. PixelFence never downloads it: if the files are missing,
this fails with instructions. It runs on the CPU in about a second per box,
so it does not compete with an image model for video memory.
"""

from __future__ import annotations

import os

import numpy as np

from .base import VisionError

REPO = "facebook/sam2.1-hiera-small"


class Sam2Segmenter:
    name = "sam2-local"

    def __init__(self, repo: str = REPO) -> None:
        self.repo = repo
        self._model = None
        self._processor = None

    def _load(self) -> None:
        if self._model is not None:
            return
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import Sam2Model, Sam2Processor

        try:
            self._processor = Sam2Processor.from_pretrained(self.repo, local_files_only=True)
            self._model = Sam2Model.from_pretrained(self.repo, local_files_only=True).eval()
        except (OSError, ValueError) as exc:
            self._model = self._processor = None
            raise VisionError(
                f"the segmentation model {self.repo} is not in the Hugging Face cache. "
                "PixelFence does not download model weights on its own; see the README "
                f"section on shaped regions for the one command that fetches it. ({exc})"
            ) from None

    def release(self) -> None:
        self._model = None
        self._processor = None

    def outline(self, image: np.ndarray, box: tuple) -> tuple[np.ndarray, float | None]:
        import torch
        from PIL import Image

        self._load()
        height, width = image.shape[:2]
        picture = Image.fromarray(np.ascontiguousarray(image[..., :3]), "RGB")
        inputs = self._processor(
            images=picture, input_boxes=[[[float(v) for v in box]]], return_tensors="pt"
        )
        with torch.no_grad():
            output = self._model(**inputs, multimask_output=False)
        masks = self._processor.post_process_masks(
            output.pred_masks.cpu(), inputs["original_sizes"]
        )[0]
        mask = np.asarray(masks).reshape(-1, height, width)[0].astype(bool)
        scores = output.iou_scores.flatten()
        return mask, (float(scores[0]) if len(scores) else None)


def create(**options) -> Sam2Segmenter:
    return Sam2Segmenter(**options)
