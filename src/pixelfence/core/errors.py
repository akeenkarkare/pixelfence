"""Exception types raised by PixelFence."""

from __future__ import annotations


class PixelFenceError(Exception):
    """Base class for every error PixelFence raises on purpose."""


class ImageFormatError(PixelFenceError):
    """The image cannot be represented losslessly as 8-bit RGB or RGBA."""


class DimensionMismatchError(PixelFenceError):
    """Two inputs that must share a shape do not."""


class InvalidMaskError(PixelFenceError):
    """A mask, bounding box, polygon or radius is not valid."""


class PreservationError(PixelFenceError):
    """Pixels outside the authorized region differ from the original."""


class SourceMismatchError(PixelFenceError):
    """A patch was applied to, or reverted from, the wrong image."""


class PatchFormatError(PixelFenceError):
    """A patch file is malformed, corrupt or of an unsupported version."""


class AccessDeniedError(PixelFenceError):
    """A path is outside the directories the workspace is allowed to read."""


class NotFoundError(PixelFenceError):
    """An image, edit or file does not exist."""
