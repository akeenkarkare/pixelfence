"""Qwen2.5-VL running on this machine, as a vision model.

This reuses the text encoder that ships inside Qwen-Image-Edit-2511 (it is a
complete Qwen2.5-VL model), so the ``qwen-local`` edit provider's files are
all it needs. It is loaded in 4-bit and uses about 6 GB of video memory, and
never downloads anything.
"""

from __future__ import annotations

import gc
import os

import numpy as np

from .base import Answer, VisionError

BASE_REPO = "Qwen/Qwen-Image-Edit-2511"
PATCH = 28  # the model sees images in 28-pixel cells
MAX_SIDE = 644  # larger inputs do not fit beside the model in 8 GB


def model_size(width: int, height: int, max_side: int = MAX_SIDE) -> tuple[int, int]:
    """The size an image is shown at: at most ``max_side``, in whole cells."""
    scale = min(1.0, max_side / max(width, height))
    return (
        max(PATCH, round(width * scale / PATCH) * PATCH),
        max(PATCH, round(height * scale / PATCH) * PATCH),
    )


class QwenVision:
    name = "qwen-local (Qwen2.5-VL from Qwen-Image-Edit-2511, 4-bit)"

    def __init__(self, max_side: int = MAX_SIDE):
        self.max_side = int(max_side)
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return
        try:
            import torch
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import LocalEntryNotFoundError
            from transformers import (
                AutoProcessor,
                BitsAndBytesConfig,
                Qwen2_5_VLForConditionalGeneration,
            )
        except ImportError as exc:
            raise VisionError(
                f'qwen-local needs the qwen extra ({exc}): pip install "pixelfence[qwen]"'
            ) from exc
        if not torch.cuda.is_available():
            raise VisionError("qwen-local needs a CUDA GPU; none is available")
        # Nothing is fetched at run time (see providers/qwen_local.py).
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("USE_HUB_KERNELS", "NO")
        try:
            config = hf_hub_download(
                BASE_REPO, "processor/preprocessor_config.json", local_files_only=True
            )
            self._processor = AutoProcessor.from_pretrained(
                os.path.dirname(config), local_files_only=True
            )
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                BASE_REPO,
                subfolder="text_encoder",
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                ),
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )
        except (LocalEntryNotFoundError, OSError) as exc:
            self.release()
            raise VisionError(
                f"the Qwen2.5-VL files from {BASE_REPO} are not in the Hugging Face "
                "cache. PixelFence does not download model weights on its own; see "
                f"the README for the files the qwen-local provider needs. ({exc})"
            ) from None

    def release(self) -> None:
        """Free the video memory, so an edit model can use it."""
        self._model = None
        self._processor = None
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except ImportError:
            pass

    def ask(self, images: list[np.ndarray], question: str, max_tokens: int = 96) -> Answer:
        from PIL import Image

        self._load()
        import torch

        shown = []
        for image in images:
            array = np.asarray(image)[..., :3]
            size = model_size(array.shape[1], array.shape[0], self.max_side)
            shown.append(Image.fromarray(array, "RGB").resize(size, Image.Resampling.LANCZOS))
        content = [{"type": "image"} for _ in shown] + [{"type": "text", "text": question}]
        try:
            prompt = self._processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
            )
            inputs = self._processor(text=[prompt], images=shown, return_tensors="pt").to("cuda")
            with torch.no_grad():
                out = self._model.generate(
                    **inputs, max_new_tokens=int(max_tokens), do_sample=False
                )
            text = self._processor.batch_decode(
                out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )[0]
            # Coordinates in the answer refer to the grid the model really used.
            cell = PATCH // 2
            seen = tuple(
                (int(w) * cell, int(h) * cell) for _t, h, w in inputs["image_grid_thw"].tolist()
            )
        except Exception as exc:  # model libraries raise many types
            raise VisionError(f"qwen-local failed: {type(exc).__name__}: {exc}") from exc
        return Answer(text=text, seen_sizes=seen)


def create(**options) -> QwenVision:
    return QwenVision(**options)
