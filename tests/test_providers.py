"""Provider pipeline tests. FakeProvider is a test double, not an AI model."""

import json
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from pixelfence import DimensionMismatchError, load_image, save_png
from pixelfence.cli import app
from pixelfence.core import masks
from pixelfence.providers import Candidate, ProviderError, generate_and_lock, get_provider
from pixelfence.providers import base as provider_base


class FakeProvider:
    """Paints the whole image one colour, ignoring the mask, optionally at another size."""

    name = "fake"

    def __init__(self, colour=(10, 200, 30), scale=1):
        self.colour, self.scale = tuple(colour), scale
        self.seen = None

    def edit(self, image, instruction, mask=None):
        self.seen = (image.shape, instruction)
        h, w = image.shape[0] * self.scale, image.shape[1] * self.scale
        out = np.empty((h, w, 3), dtype=np.uint8)
        out[:] = self.colour
        return Candidate(image=out, provider="fake", model="test-double", details={"steps": 0})


def _image(channels=3):
    rng = np.random.default_rng(1)
    return rng.integers(0, 256, (40, 60, channels), dtype=np.uint8)


def test_provider_output_is_fenced_and_recorded():
    original = _image()
    mask = masks.from_bbox(original.shape, (10, 5, 30, 25))
    result, candidate = generate_and_lock(original, "make it green", mask, FakeProvider())
    assert result.report["status"] == "success"
    assert result.report["outside_mask_changed_pixels"] == 0
    assert np.array_equal(result.image[~mask], original[~mask])
    assert (result.image[mask] == (10, 200, 30)).all()
    assert (candidate == (10, 200, 30)).all()
    assert result.report["provider"] == {"name": "fake", "model": "test-double", "steps": 0}
    assert result.patch.provider["model"] == "test-double"


def test_other_size_is_rejected_unless_resize_is_requested():
    original = _image()
    mask = masks.from_bbox(original.shape, (10, 5, 30, 25))
    with pytest.raises(DimensionMismatchError, match="resize_candidate"):
        generate_and_lock(original, "x", mask, FakeProvider(scale=2))
    result, candidate = generate_and_lock(
        original, "x", mask, FakeProvider(scale=2), resize_candidate=True
    )
    assert candidate.shape == original.shape
    assert result.report["provider"]["candidate_resized_from"] == [120, 80]
    assert result.report["outside_mask_changed_pixels"] == 0


def test_alpha_is_kept_from_the_original():
    original = _image(4)
    mask = masks.from_bbox(original.shape, (0, 0, 60, 40))
    provider = FakeProvider()
    result, _ = generate_and_lock(original, "x", mask, provider)
    assert provider.seen[0] == (40, 60, 3)
    assert np.array_equal(result.image[..., 3], original[..., 3])


def test_bad_provider_output_and_empty_instruction_are_rejected():
    original = _image()
    mask = masks.from_bbox(original.shape, (0, 0, 10, 10))

    class Broken(FakeProvider):
        def edit(self, image, instruction, mask=None):
            return Candidate(image="rm -rf /", provider="broken", model="m")

    with pytest.raises(ProviderError):
        generate_and_lock(original, "x", mask, Broken())
    with pytest.raises(ProviderError):
        generate_and_lock(original, "   ", mask, FakeProvider())


def test_unknown_provider_is_an_error():
    with pytest.raises(ProviderError, match="unknown provider"):
        get_provider("no-such-model")


def test_cli_edit_with_a_registered_provider(tmp_path, monkeypatch):
    monkeypatch.setitem(provider_base._PROVIDERS, "fake", f"{__name__}:FakeProvider")
    source = tmp_path / "in.png"
    save_png(_image(), source)
    out, raw = tmp_path / "out.png", tmp_path / "raw.png"
    result = CliRunner().invoke(
        app,
        ["edit", str(source), "-i", "make it red", "--provider", "fake", "--bbox", "10,5,30,25",
         "--option", "colour=[250, 0, 0]", "-o", str(out), "--candidate-out", str(raw)],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["status"] == "success"
    assert report["raw_candidate"]["status"] == "failed"
    assert report["raw_candidate"]["outside_mask_changed_pixels"] > 0
    assert (load_image(out)[5:25, 10:30] == (250, 0, 0)).all()
    assert Image.open(raw).size == (60, 40)


def test_cli_edit_needs_a_region(tmp_path):
    source = tmp_path / "in.png"
    save_png(_image(), source)
    result = CliRunner().invoke(
        app, ["edit", str(source), "-i", "x", "--provider", "fake", "-o", str(tmp_path / "o.png")]
    )
    assert result.exit_code == 2


def test_qwen_local_is_registered_without_importing_model_libraries():
    assert "qwen-local" in provider_base.available_providers()
    # Listing providers must not pull in torch or diffusers.
    code = (
        "import sys, pixelfence.providers.base as b; b.available_providers(); "
        "sys.exit(any(m in sys.modules for m in ('torch', 'diffusers')))"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
