"""Exception types raised by PixelLock."""

from __future__ import annotations


class PixelLockError(Exception):
    """Base class for every error PixelLock raises on purpose."""


class ImageFormatError(PixelLockError):
    """The image cannot be represented losslessly as 8-bit RGB or RGBA."""


class DimensionMismatchError(PixelLockError):
    """Two inputs that must share a shape do not."""


class InvalidMaskError(PixelLockError):
    """A mask, bounding box, polygon or radius is not valid."""


class PreservationError(PixelLockError):
    """Pixels outside the authorized region differ from the original."""


class SourceMismatchError(PixelLockError):
    """A patch was applied to, or reverted from, the wrong image."""


class PatchFormatError(PixelLockError):
    """A patch file is malformed, corrupt or of an unsupported version."""


class AccessDeniedError(PixelLockError):
    """A path is outside the directories the workspace is allowed to read."""


class NotFoundError(PixelLockError):
    """An image, edit or file does not exist."""
