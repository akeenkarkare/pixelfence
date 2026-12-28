"""Image ingestion, normalisation, hashing and lossless output.

What the pixel-preservation guarantee applies to
------------------------------------------------
Every image is normalised once, at ingestion, to a ``uint8`` NumPy array of
shape ``(H, W, 3)`` (RGB) or ``(H, W, 4)`` (RGBA, straight alpha). All
guarantees are statements about that array:

* EXIF orientation is applied, so the array is in display orientation.
* Modes ``1``, ``L``, ``LA``, ``P``, ``RGB`` and ``RGBA`` are accepted because
  they convert to RGB/RGBA without loss. Anything else (CMYK, 16-bit
  greyscale, float, ...) is rejected rather than converted lossily.
* No colour management is performed. An embedded ICC profile is ignored and is
  not carried into the output.
* Pillow decodes 16-bit-per-channel RGB PNGs to 8 bits before PixelFence sees
  them; the guarantee covers the decoded 8-bit values.
* Multi-frame images are rejected.

Loaded arrays are read-only: the original is treated as immutable.
"""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image, ImageOps

from .errors import ImageFormatError, PreservationError

DEFAULT_MAX_PIXELS = 100_000_000
_SUPPORTED_MODES = frozenset({"1", "L", "LA", "P", "RGB", "RGBA"})

ImageSource = Union[str, "os.PathLike[str]", Image.Image, np.ndarray]


def validate_image(array: object) -> np.ndarray:
    """Return ``array`` unchanged if it is a valid normalised image, else raise."""
    if not isinstance(array, np.ndarray):
        raise ImageFormatError(f"expected a NumPy array, got {type(array).__name__}")
    if array.dtype != np.uint8:
        raise ImageFormatError(f"image must be uint8, got {array.dtype}")
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ImageFormatError(
            f"image must have shape (H, W, 3) or (H, W, 4), got {array.shape}"
        )
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ImageFormatError("image has zero width or height")
    return array


def _check_size(width: int, height: int, max_pixels: int) -> None:
    if width * height > max_pixels:
        raise ImageFormatError(
            f"image is {width}x{height} = {width * height} pixels, "
            f"over the limit of {max_pixels}"
        )


def _freeze(array: np.ndarray) -> np.ndarray:
    array = np.ascontiguousarray(array)
    array.flags.writeable = False
    return array


def _normalise(img: Image.Image, max_pixels: int) -> np.ndarray:
    width, height = img.size
    _check_size(width, height, max_pixels)
    if getattr(img, "n_frames", 1) > 1:
        raise ImageFormatError("multi-frame images are not supported")
    if img.mode not in _SUPPORTED_MODES:
        raise ImageFormatError(
            f"image mode {img.mode!r} cannot be converted to 8-bit RGB/RGBA "
            "without loss; convert it explicitly first"
        )
    has_alpha = img.mode in ("LA", "RGBA") or "transparency" in img.info
    img = ImageOps.exif_transpose(img)
    array = np.array(img.convert("RGBA" if has_alpha else "RGB"), dtype=np.uint8)
    return _freeze(array)


def load_image(source: ImageSource, *, max_pixels: int = DEFAULT_MAX_PIXELS) -> np.ndarray:
    """Load and normalise an image to a read-only uint8 RGB or RGBA array.

    ``source`` may be a file path, a PIL image or an already-normalised array
    (which is copied, never modified).
    """
    if isinstance(source, np.ndarray):
        array = validate_image(source)
        _check_size(array.shape[1], array.shape[0], max_pixels)
        return _freeze(array.copy())
    if isinstance(source, Image.Image):
        return _normalise(source, max_pixels)
    path = Path(source)
    try:
        with Image.open(path) as img:
            return _normalise(img, max_pixels)
    except FileNotFoundError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageFormatError(f"{path}: image is too large to decode safely") from exc
    except (Image.UnidentifiedImageError, OSError) as exc:
        raise ImageFormatError(f"cannot read image {path}: {exc}") from exc


def load_image_bytes(data: bytes, *, max_pixels: int = DEFAULT_MAX_PIXELS) -> np.ndarray:
    """Decode and normalise an encoded image (PNG, JPEG, ...) held in memory."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            return _normalise(img, max_pixels)
    except Image.DecompressionBombError as exc:
        raise ImageFormatError("image is too large to decode safely") from exc
    except (Image.UnidentifiedImageError, OSError) as exc:
        raise ImageFormatError(f"cannot decode image data: {exc}") from exc


def image_hash(array: np.ndarray) -> str:
    """Content hash of a normalised image: shape plus raw pixel bytes."""
    array = validate_image(array)
    digest = hashlib.sha256()
    h, w, c = array.shape
    digest.update(f"pixelfence:v1:{h}x{w}x{c}:uint8:".encode("ascii"))
    digest.update(memoryview(np.ascontiguousarray(array)))
    return "sha256:" + digest.hexdigest()


def save_png(array: np.ndarray, path: str | os.PathLike[str], *, verify: bool = True) -> Path:
    """Write ``array`` as a lossless PNG and, by default, read it back to prove it."""
    array = validate_image(array)
    path = Path(path)
    if path.suffix.lower() != ".png":
        raise ImageFormatError(
            f"output must be a .png file to stay lossless, got {path.name!r}"
        )
    Image.fromarray(array).save(path, format="PNG")
    if verify:
        with Image.open(path) as img:
            back = np.array(img)
        if back.shape != array.shape or not np.array_equal(back, array):
            raise PreservationError(f"{path}: PNG round trip did not reproduce the pixels")
    return path
