"""PixelFence: a deterministic image editing layer for probabilistic AI agents."""

from .core import masks
from .core.compositor import composite
from .core.errors import (
    DimensionMismatchError,
    ImageFormatError,
    InvalidMaskError,
    PatchFormatError,
    PixelFenceError,
    PreservationError,
    SourceMismatchError,
)
from .core.image import image_hash, load_image, save_png
from .core.masks import load_mask
from .core.patch import ImagePatch, apply_patches, create_patch, revert_patches
from .core.verification import VerificationReport, diff_image, verify
from .editor import EditResult, lock_edit

__version__ = "0.1.0"

__all__ = [
    "DimensionMismatchError",
    "EditResult",
    "ImageFormatError",
    "ImagePatch",
    "InvalidMaskError",
    "PatchFormatError",
    "PixelFenceError",
    "PreservationError",
    "SourceMismatchError",
    "VerificationReport",
    "apply_patches",
    "composite",
    "create_patch",
    "diff_image",
    "image_hash",
    "load_image",
    "load_mask",
    "lock_edit",
    "masks",
    "revert_patches",
    "save_png",
    "verify",
]
