"""A controlled on-disk store for images and patches.

Servers (MCP, and later REST) never touch arbitrary paths. Everything goes
through a :class:`Workspace`, which:

* only reads files inside an explicit list of allowed directories, after
  resolving symlinks and ``..``;
* never fetches URLs;
* enforces a file-size limit before decoding and a pixel limit while decoding;
* stores each image as a normalised PNG under an id derived from its content
  hash, so ids are stable and cannot be used for path traversal.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .core.errors import AccessDeniedError, ImageFormatError, NotFoundError
from .core.image import (
    DEFAULT_MAX_PIXELS,
    image_hash,
    load_image,
    load_image_bytes,
    save_png,
    validate_image,
)
from .core.patch import ImagePatch

DEFAULT_MAX_FILE_BYTES = 50 * 1024 * 1024

_IMAGE_ID = re.compile(r"^img_[0-9a-f]{16}$")
_EDIT_ID = re.compile(r"^edit_[0-9a-f]{16}$")


def default_workspace_dir() -> Path:
    return Path.home() / ".pixelfence" / "workspace"


def image_id_for(content_hash: str) -> str:
    """The workspace id of the image with this content hash."""
    return "img_" + content_hash.split(":", 1)[-1][:16]


class Workspace:
    def __init__(
        self,
        root: str | os.PathLike[str],
        allowed_dirs: Iterable[str | os.PathLike[str]] = (),
        *,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
        max_pixels: int = DEFAULT_MAX_PIXELS,
    ) -> None:
        self.root = Path(root).resolve()
        self.images_dir = self.root / "images"
        self.patches_dir = self.root / "patches"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.patches_dir.mkdir(parents=True, exist_ok=True)
        self.allowed_dirs = [self.root] + [Path(d).resolve() for d in allowed_dirs]
        self.max_file_bytes = int(max_file_bytes)
        self.max_pixels = int(max_pixels)

    # -- reading user files -------------------------------------------------

    def resolve_input(self, path: str | os.PathLike[str]) -> Path:
        """Validate a user-supplied path and return its real location."""
        text = os.fspath(path)
        if "://" in text:
            raise AccessDeniedError("URLs are not fetched; give a local file path")
        if "\x00" in text:
            raise AccessDeniedError("invalid path")
        candidate = Path(text)
        if not candidate.is_absolute():
            raise AccessDeniedError(f"path must be absolute, got {text!r}")
        try:
            resolved = candidate.resolve(strict=True)
        except (OSError, RuntimeError):
            raise NotFoundError(f"file not found: {text}") from None
        if not any(resolved.is_relative_to(base) for base in self.allowed_dirs):
            allowed = ", ".join(str(d) for d in self.allowed_dirs)
            raise AccessDeniedError(
                f"{resolved} is outside the allowed directories ({allowed})"
            )
        if not resolved.is_file():
            raise NotFoundError(f"not a file: {resolved}")
        size = resolved.stat().st_size
        if size > self.max_file_bytes:
            raise ImageFormatError(
                f"{resolved.name} is {size} bytes, over the limit of {self.max_file_bytes}"
            )
        return resolved

    def register_path(self, path: str | os.PathLike[str]) -> str:
        """Copy an image file from an allowed directory into the workspace."""
        return self.put(load_image(self.resolve_input(path), max_pixels=self.max_pixels))

    def register_bytes(self, data: bytes) -> str:
        """Store an encoded image supplied directly as bytes."""
        if len(data) > self.max_file_bytes:
            raise ImageFormatError(
                f"image data is {len(data)} bytes, over the limit of {self.max_file_bytes}"
            )
        return self.put(load_image_bytes(data, max_pixels=self.max_pixels))

    # -- writing user files -------------------------------------------------

    def _check_path_text(self, path: str | os.PathLike[str]) -> Path:
        text = os.fspath(path)
        if "://" in text:
            raise AccessDeniedError("URLs are not supported; give a local file path")
        if "\x00" in text:
            raise AccessDeniedError("invalid path")
        candidate = Path(text)
        if not candidate.is_absolute():
            raise AccessDeniedError(f"path must be absolute, got {text!r}")
        return candidate

    def resolve_output(self, path: str | os.PathLike[str], *, overwrite: bool = False) -> Path:
        """Validate where a result may be written and return the real target.

        The target must be a ``.png`` in an existing folder inside an allowed
        directory (never inside the workspace's own store), must not be a
        link, and must not already exist unless ``overwrite`` is set.
        """
        candidate = self._check_path_text(path)
        if candidate.suffix.lower() != ".png":
            raise ImageFormatError(
                f"output must be a .png file to stay lossless, got {candidate.name!r}"
            )
        try:
            parent = candidate.parent.resolve(strict=True)
        except (OSError, RuntimeError):
            raise NotFoundError(f"folder does not exist: {candidate.parent}") from None
        target = parent / candidate.name
        inside = any(target.is_relative_to(base) for base in self.allowed_dirs[1:])
        if not inside or target.is_relative_to(self.root):
            allowed = ", ".join(str(d) for d in self.allowed_dirs[1:]) or "none configured"
            raise AccessDeniedError(
                f"{target} is outside the directories results may be written to ({allowed})"
            )
        if target.is_symlink():
            raise AccessDeniedError(f"refusing to write through a link: {target}")
        if target.exists():
            if not target.is_file():
                raise AccessDeniedError(f"{target} exists and is not a file")
            if not overwrite:
                raise AccessDeniedError(
                    f"{target} already exists; choose another name or set overwrite"
                )
        return target

    def export(self, image_id: str, path: str | os.PathLike[str], *, overwrite: bool = False) -> Path:
        """Write a stored image as a PNG to a user-chosen path."""
        target = self.resolve_output(path, overwrite=overwrite)
        save_png(self.get(image_id), target)
        return target

    # -- images -------------------------------------------------------------

    def put(self, array: np.ndarray) -> str:
        """Store a normalised image and return its id. Idempotent."""
        array = validate_image(array)
        image_id = image_id_for(image_hash(array))
        target = self.images_dir / f"{image_id}.png"
        if not target.exists():
            temporary = self.images_dir / f".{image_id}.{os.getpid()}.tmp.png"
            save_png(array, temporary)
            os.replace(temporary, target)
        return image_id

    def image_path(self, image_id: str) -> Path:
        if not isinstance(image_id, str) or not _IMAGE_ID.match(image_id):
            raise NotFoundError(f"invalid image id: {image_id!r}")
        path = self.images_dir / f"{image_id}.png"
        if not path.is_file():
            raise NotFoundError(f"unknown image id: {image_id}")
        return path

    def get(self, image_id: str) -> np.ndarray:
        return load_image(self.image_path(image_id), max_pixels=self.max_pixels)

    # -- patches ------------------------------------------------------------

    def _patch_path(self, edit_id: str) -> Path:
        if not isinstance(edit_id, str) or not _EDIT_ID.match(edit_id):
            raise NotFoundError(f"invalid edit id: {edit_id!r}")
        return self.patches_dir / f"{edit_id}.pfpatch"

    def save_patch(self, patch: ImagePatch) -> str:
        edit_id = "edit_" + patch.patch_id[:16]
        patch.save(self._patch_path(edit_id))
        return edit_id

    def load_patch(self, edit_id: str) -> ImagePatch:
        path = self._patch_path(edit_id)
        if not path.is_file():
            raise NotFoundError(f"unknown edit id: {edit_id}")
        return ImagePatch.load(path, max_pixels=self.max_pixels)

    def patch_path(self, edit_id: str) -> Path:
        path = self._patch_path(edit_id)
        if not path.is_file():
            raise NotFoundError(f"unknown edit id: {edit_id}")
        return path
