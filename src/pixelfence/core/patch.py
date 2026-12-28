"""Reversible image patches: something like Git commits for raster images.

File format (``.pfpatch``, version 1)
-------------------------------------
A ZIP archive containing exactly these members:

``manifest.json``
    UTF-8 JSON with ``format`` (``"pixelfence-patch"``), ``format_version``,
    ``patch_id``, ``source_hash``, ``result_hash``, ``height``, ``width``,
    ``channels``, ``changed_pixels``, ``instruction``, ``method``,
    ``provider``, ``timestamp``, ``verification`` and ``payload_sha256``.
``authorized_mask.bin`` / ``changed_mask.bin``
    The masks in row-major order, one bit per pixel (``numpy.packbits``).
``original_values.bin`` / ``replacement_values.bin``
    ``changed_pixels * channels`` raw bytes: the pixel values of the changed
    pixels, in row-major order, before and after the edit.

The format holds data only. Nothing in it is executed, and loading checks
every size and checksum before trusting the contents.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import IO, Union

import numpy as np

from .errors import (
    DimensionMismatchError,
    PatchFormatError,
    PreservationError,
    SourceMismatchError,
)
from .image import DEFAULT_MAX_PIXELS, image_hash, validate_image
from .masks import as_mask
from .verification import changed_mask, verify

FORMAT_NAME = "pixelfence-patch"
FORMAT_VERSION = 1
MAX_MANIFEST_BYTES = 1_000_000

_MANIFEST = "manifest.json"
_AUTHORIZED = "authorized_mask.bin"
_CHANGED = "changed_mask.bin"
_ORIGINAL = "original_values.bin"
_REPLACEMENT = "replacement_values.bin"
_PAYLOADS = (_AUTHORIZED, _CHANGED, _ORIGINAL, _REPLACEMENT)

PatchFile = Union[str, "os.PathLike[str]", IO[bytes]]


def _pack(mask: np.ndarray) -> bytes:
    return np.packbits(mask.ravel()).tobytes()


def _unpack(data: bytes, h: int, w: int) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), count=h * w)
    return bits.reshape(h, w).astype(bool)


@dataclass(eq=False)
class ImagePatch:
    """One edit: which pixels changed, what they were and what they became."""

    patch_id: str
    source_hash: str
    result_hash: str
    shape: tuple[int, int, int]
    instruction: str
    authorized_mask: np.ndarray
    changed_mask: np.ndarray
    original_values: np.ndarray
    replacement_values: np.ndarray
    method: str
    provider: dict | None
    timestamp: str
    verification: dict

    @property
    def changed_pixels(self) -> int:
        return int(self.original_values.shape[0])

    def summary(self) -> dict:
        """Everything except the pixel data, as plain JSON-compatible values."""
        h, w, c = self.shape
        return {
            "format": FORMAT_NAME,
            "format_version": FORMAT_VERSION,
            "patch_id": self.patch_id,
            "source_hash": self.source_hash,
            "result_hash": self.result_hash,
            "height": h,
            "width": w,
            "channels": c,
            "changed_pixels": self.changed_pixels,
            "instruction": self.instruction,
            "method": self.method,
            "provider": self.provider,
            "timestamp": self.timestamp,
            "verification": self.verification,
        }

    def _write(self, image: np.ndarray, expected: str, values: np.ndarray, produces: str, verb: str) -> np.ndarray:
        image = validate_image(image)
        if tuple(image.shape) != tuple(self.shape):
            raise SourceMismatchError(
                f"cannot {verb} patch {self.patch_id}: image has shape {image.shape}, "
                f"patch expects {tuple(self.shape)}"
            )
        actual = image_hash(image)
        if actual != expected:
            raise SourceMismatchError(
                f"cannot {verb} patch {self.patch_id}: image hash {actual} does not "
                f"match the expected {expected}"
            )
        out = image.copy()
        out[self.changed_mask] = values
        if image_hash(out) != produces:
            raise PatchFormatError(
                f"patch {self.patch_id} is inconsistent: it does not produce the image it records"
            )
        return out

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Apply the edit to the exact source image it was created from."""
        return self._write(image, self.source_hash, self.replacement_values, self.result_hash, "apply")

    def revert(self, image: np.ndarray) -> np.ndarray:
        """Undo the edit, restoring the source image bit for bit."""
        return self._write(image, self.result_hash, self.original_values, self.source_hash, "revert")

    def save(self, file: PatchFile) -> None:
        payloads = {
            _AUTHORIZED: _pack(self.authorized_mask),
            _CHANGED: _pack(self.changed_mask),
            _ORIGINAL: np.ascontiguousarray(self.original_values).tobytes(),
            _REPLACEMENT: np.ascontiguousarray(self.replacement_values).tobytes(),
        }
        manifest = self.summary()
        manifest["payload_sha256"] = {
            name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()
        }
        try:
            text = json.dumps(manifest, indent=2, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise PatchFormatError(f"patch metadata is not JSON-serialisable: {exc}") from exc
        with zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(_MANIFEST, text)
            for name, data in payloads.items():
                archive.writestr(name, data)

    @classmethod
    def load(cls, file: PatchFile, *, max_pixels: int = DEFAULT_MAX_PIXELS) -> ImagePatch:
        try:
            with zipfile.ZipFile(file) as archive:
                return cls._read(archive, max_pixels)
        except zipfile.BadZipFile as exc:
            raise PatchFormatError(f"not a valid PixelFence patch file: {exc}") from exc

    @classmethod
    def _read(cls, archive: zipfile.ZipFile, max_pixels: int) -> ImagePatch:
        names = set(archive.namelist())
        missing = {_MANIFEST, *_PAYLOADS} - names
        if missing:
            raise PatchFormatError(f"patch file is missing {sorted(missing)}")
        if archive.getinfo(_MANIFEST).file_size > MAX_MANIFEST_BYTES:
            raise PatchFormatError("patch manifest is too large")
        try:
            manifest = json.loads(archive.read(_MANIFEST).decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise PatchFormatError(f"patch manifest is not valid JSON: {exc}") from exc
        if not isinstance(manifest, dict) or manifest.get("format") != FORMAT_NAME:
            raise PatchFormatError("file is not a PixelFence patch")
        if manifest.get("format_version") != FORMAT_VERSION:
            raise PatchFormatError(
                f"unsupported patch format version {manifest.get('format_version')!r}; "
                f"this build reads version {FORMAT_VERSION}"
            )

        def need(key: str, kind: type):
            value = manifest.get(key)
            if isinstance(value, bool) or not isinstance(value, kind):
                raise PatchFormatError(f"patch manifest field {key!r} is missing or invalid")
            return value

        h, w, c = need("height", int), need("width", int), need("channels", int)
        n = need("changed_pixels", int)
        if h <= 0 or w <= 0 or c not in (3, 4) or h * w > max_pixels:
            raise PatchFormatError(f"patch declares unsupported image dimensions {w}x{h}x{c}")
        if not 0 <= n <= h * w:
            raise PatchFormatError("patch declares an impossible number of changed pixels")
        checksums = need("payload_sha256", dict)
        provider = manifest.get("provider")
        if provider is not None and not isinstance(provider, dict):
            raise PatchFormatError("patch manifest field 'provider' is invalid")

        mask_bytes = (h * w + 7) // 8
        sizes = {_AUTHORIZED: mask_bytes, _CHANGED: mask_bytes, _ORIGINAL: n * c, _REPLACEMENT: n * c}
        data = {}
        for name, size in sizes.items():
            if archive.getinfo(name).file_size != size:
                raise PatchFormatError(f"patch member {name} has the wrong size")
            blob = archive.read(name)
            if len(blob) != size or hashlib.sha256(blob).hexdigest() != checksums.get(name):
                raise PatchFormatError(f"patch member {name} failed its integrity check")
            data[name] = blob

        authorized = _unpack(data[_AUTHORIZED], h, w)
        changed = _unpack(data[_CHANGED], h, w)
        if int(np.count_nonzero(changed)) != n:
            raise PatchFormatError("patch changed-pixel mask does not match its pixel data")
        if np.any(changed & ~authorized):
            raise PatchFormatError("patch records changes outside its authorized mask")

        return cls(
            patch_id=need("patch_id", str),
            source_hash=need("source_hash", str),
            result_hash=need("result_hash", str),
            shape=(h, w, c),
            instruction=need("instruction", str),
            authorized_mask=authorized,
            changed_mask=changed,
            original_values=np.frombuffer(data[_ORIGINAL], dtype=np.uint8).reshape(n, c),
            replacement_values=np.frombuffer(data[_REPLACEMENT], dtype=np.uint8).reshape(n, c),
            method=need("method", str),
            provider=provider,
            timestamp=need("timestamp", str),
            verification=need("verification", dict),
        )


def create_patch(
    original: np.ndarray,
    result: np.ndarray,
    authorized_mask: object,
    *,
    instruction: str = "",
    method: str = "manual",
    provider: dict | None = None,
) -> ImagePatch:
    """Record the difference between ``original`` and ``result`` as a patch.

    Raises ``PreservationError`` if ``result`` differs from ``original``
    anywhere outside ``authorized_mask``. The new patch is reverted once
    against ``result`` to confirm it really restores ``original``.
    """
    original = validate_image(original)
    result = validate_image(result)
    if original.shape != result.shape:
        raise DimensionMismatchError(
            f"images have different shapes: {original.shape} and {result.shape}"
        )
    authorized = as_mask(authorized_mask, original.shape)
    report = verify(original, result, authorized)
    if report.outside_mask_changed_pixels:
        raise PreservationError(
            f"{report.outside_mask_changed_pixels} pixel(s) outside the authorized "
            "region differ from the original; refusing to create a patch"
        )
    changed = changed_mask(original, result)
    patch = ImagePatch(
        patch_id=uuid.uuid4().hex,
        source_hash=report.source_hash,
        result_hash=report.result_hash,
        shape=tuple(int(v) for v in original.shape),
        instruction=str(instruction),
        authorized_mask=authorized,
        changed_mask=changed,
        original_values=original[changed].copy(),
        replacement_values=result[changed].copy(),
        method=str(method),
        provider=provider,
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        verification={},
    )
    restored = patch.revert(result)
    reversible = "passed" if np.array_equal(restored, original) else "failed"
    patch.verification = replace(report, reversible=reversible).to_dict()
    return patch


def apply_patches(image: np.ndarray, patches: Iterable[ImagePatch]) -> np.ndarray:
    """Apply a sequence of patches in order. Each must match the previous result."""
    for patch in patches:
        image = patch.apply(image)
    return image


def revert_patches(image: np.ndarray, patches: Iterable[ImagePatch]) -> np.ndarray:
    """Undo a sequence of patches, given in the order they were applied."""
    for patch in reversed(list(patches)):
        image = patch.revert(image)
    return image
