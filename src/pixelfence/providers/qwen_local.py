"""Qwen-Image-Edit-2511 running on this machine, sized for an 8 GB GPU.

Needs the ``qwen`` extra (torch, diffusers, transformers, bitsandbytes, gguf,
peft) and about 31 GB of model files already in the Hugging Face cache. This
module never downloads anything: if a file is missing it says which one.

The model is too big for 8 GB of video memory, so each edit runs in two
stages that never share the card:

1. the text encoder (loaded in 4-bit) reads the instruction and the image,
   then is unloaded;
2. the 4-bit GGUF transformer is streamed through the GPU layer by layer.

The model ignores the mask. It redraws the whole image at about one megapixel,
which is exactly why its output has to be fenced afterwards.
"""

from __future__ import annotations

import gc
import math
import os
import time

import numpy as np

from .base import Candidate, ProviderError

BASE_REPO = "Qwen/Qwen-Image-Edit-2511"
GGUF_REPO = "unsloth/Qwen-Image-Edit-2511-GGUF"
GGUF_FILE = "qwen-image-edit-2511-Q4_K_M.gguf"
LORA_REPO = "lightx2v/Qwen-Image-Edit-2511-Lightning"
LORA_FILE = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"

_CONDITION_AREA = 384 * 384


def _cached(repo: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return hf_hub_download(repo, filename, local_files_only=True)
    except LocalEntryNotFoundError:
        raise ProviderError(
            f"{filename} from {repo} is not in the Hugging Face cache. "
            "PixelFence does not download model weights on its own; see the "
            "README for the files the qwen-local provider needs."
        ) from None


def _dimensions(target_area: int, ratio: float) -> tuple[int, int]:
    width = math.sqrt(target_area * ratio)
    height = width / ratio
    return round(width / 32) * 32, round(height / 32) * 32


class QwenLocalProvider:
    name = "qwen-local"

    def __init__(
        self,
        steps: int | None = None,
        seed: int = 0,
        lightning: bool = True,
        gguf_file: str = GGUF_FILE,
        gguf_repo: str = GGUF_REPO,
    ):
        self.lightning = bool(lightning)
        self.steps = int(steps) if steps is not None else (4 if self.lightning else 40)
        self.seed = int(seed)
        self.gguf_repo = gguf_repo
        self.gguf_file = gguf_file
        self._pipe = None

    # -- stage 1 -----------------------------------------------------------
    def _encode(self, pil_image, instruction: str):
        import torch
        from diffusers import QwenImageEditPlusPipeline
        from transformers import BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

        encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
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
        pipe = QwenImageEditPlusPipeline.from_pretrained(
            BASE_REPO,
            text_encoder=encoder,
            transformer=None,
            vae=None,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        width, height = _dimensions(_CONDITION_AREA, pil_image.width / pil_image.height)
        condition = pil_image.resize((width, height))
        with torch.no_grad():
            embeds, embeds_mask = pipe.encode_prompt(
                prompt=instruction, image=[condition], device=torch.device("cuda")
            )
        embeds = embeds.to("cpu")
        embeds_mask = embeds_mask.to("cpu") if embeds_mask is not None else None
        del pipe, encoder
        gc.collect()
        torch.cuda.empty_cache()
        return embeds, embeds_mask

    # -- stage 2 -----------------------------------------------------------
    def _load_pipe(self):
        if self._pipe is not None:
            return self._pipe
        import torch
        from diffusers import (
            FlowMatchEulerDiscreteScheduler,
            GGUFQuantizationConfig,
            QwenImageEditPlusPipeline,
            QwenImageTransformer2DModel,
        )

        gguf_path = _cached(self.gguf_repo, self.gguf_file)
        transformer = QwenImageTransformer2DModel.from_single_file(
            gguf_path,
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
            config=BASE_REPO,
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        pipe = QwenImageEditPlusPipeline.from_pretrained(
            BASE_REPO,
            transformer=transformer,
            text_encoder=None,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        if self.lightning:
            pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
                pipe.scheduler.config,
                base_shift=math.log(3),
                max_shift=math.log(3),
                use_dynamic_shifting=True,
                shift_terminal=None,
            )
            pipe.load_lora_weights(_cached(LORA_REPO, LORA_FILE))
        pipe.transformer.enable_group_offload(
            onload_device=torch.device("cuda"),
            offload_device=torch.device("cpu"),
            offload_type="leaf_level",
            use_stream=True,
            # Pin memory per group on demand; pinning all 12.8 GB up front
            # fails on Windows.
            low_cpu_mem_usage=True,
        )
        pipe.vae.to("cuda")
        pipe.vae.enable_tiling()
        pipe.set_progress_bar_config(disable=True)
        self._pipe = pipe
        return pipe

    def release(self) -> None:
        """Free the video memory, so another model can use it."""
        self._pipe = None
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except ImportError:
            pass

    def edit(
        self, image: np.ndarray, instruction: str, mask: np.ndarray | None = None
    ) -> Candidate:
        try:
            import torch
            from PIL import Image
        except ImportError as exc:
            raise ProviderError(f"qwen-local needs torch: {exc}") from exc
        if not torch.cuda.is_available():
            raise ProviderError("qwen-local needs a CUDA GPU; none is available")
        _cached(self.gguf_repo, self.gguf_file)  # fail early, before a slow load
        # Nothing is fetched at run time: no weights, and no optional compiled
        # "hub kernels" that transformers would otherwise download and run.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("USE_HUB_KERNELS", "NO")

        pil_image = Image.fromarray(np.asarray(image)[..., :3], "RGB")
        try:
            # The encoder and the transformer cannot share 8 GB, so the
            # denoising pipeline is dropped while the encoder is loaded.
            self._pipe = None
            gc.collect()
            torch.cuda.empty_cache()

            t0 = time.perf_counter()
            embeds, embeds_mask = self._encode(pil_image, instruction)
            t1 = time.perf_counter()
            pipe = self._load_pipe()
            t2 = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                out = pipe(
                    image=[pil_image],
                    prompt_embeds=embeds.to("cuda", torch.bfloat16),
                    prompt_embeds_mask=(
                        embeds_mask.to("cuda") if embeds_mask is not None else None
                    ),
                    num_inference_steps=self.steps,
                    true_cfg_scale=1.0 if self.lightning else 4.0,
                    generator=torch.Generator("cpu").manual_seed(self.seed),
                ).images[0]
            t3 = time.perf_counter()
        except ProviderError:
            raise
        except Exception as exc:  # model libraries raise many types
            raise ProviderError(f"qwen-local failed: {type(exc).__name__}: {exc}") from exc

        return Candidate(
            image=np.asarray(out.convert("RGB"), dtype=np.uint8),
            provider=self.name,
            model=f"{BASE_REPO} ({self.gguf_file})",
            details={
                "steps": self.steps,
                "seed": self.seed,
                "lightning_lora": self.lightning,
                "mask_used_by_model": False,
                "output_size": [out.width, out.height],
                "seconds_encode": round(t1 - t0, 1),
                "seconds_load": round(t2 - t1, 1),
                "seconds_denoise": round(t3 - t2, 1),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            },
        )


def create(**options) -> QwenLocalProvider:
    return QwenLocalProvider(**options)
