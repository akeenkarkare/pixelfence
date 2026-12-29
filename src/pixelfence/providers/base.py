"""The provider interface: one method that turns an image and an instruction
into a candidate edit.

A provider is an image model, local or hosted. PixelFence never trusts its
output: the candidate is validated and then fenced like any other edit, so a
provider cannot change pixels outside the authorized region.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from ..core.errors import PixelFenceError


class ProviderError(PixelFenceError):
    """A provider is unknown, not installed, or failed to produce an image."""


@dataclass
class Candidate:
    """What a provider returned.

    ``image`` is an (H, W, 3) or (H, W, 4) uint8 array. ``details`` holds
    plain JSON-compatible facts about the run (steps, seed, timings); it is
    recorded in the patch and must not contain secrets.
    """

    image: np.ndarray
    provider: str
    model: str
    details: dict = field(default_factory=dict)


@runtime_checkable
class EditProvider(Protocol):
    name: str

    def edit(
        self, image: np.ndarray, instruction: str, mask: np.ndarray | None = None
    ) -> Candidate:
        """Return an edited version of ``image`` (RGB uint8).

        ``mask`` is the authorized region, offered as a hint. A provider may
        ignore it; PixelFence enforces it afterwards either way.
        """
        ...


# name -> "module:factory". Factories are imported only when asked for, so the
# core package never imports a model library.
_PROVIDERS: dict[str, str] = {
    "qwen-local": "pixelfence.providers.qwen_local:create",
}


def register_provider(name: str, target: str) -> None:
    _PROVIDERS[name] = target


def available_providers() -> list[str]:
    return sorted(_PROVIDERS)


def get_provider(name: str, **options) -> EditProvider:
    """Build the provider registered as ``name``."""
    try:
        module_name, factory_name = _PROVIDERS[name].split(":")
    except KeyError:
        known = ", ".join(available_providers()) or "none"
        raise ProviderError(f"unknown provider {name!r} (available: {known})") from None
    try:
        factory = getattr(importlib.import_module(module_name), factory_name)
    except ImportError as exc:
        raise ProviderError(
            f"provider {name!r} needs packages that are not installed: {exc}"
        ) from exc
    return factory(**options)
