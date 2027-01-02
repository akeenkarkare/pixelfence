"""Object-shaped regions: a box narrowed to a segmentation model's outline.

These tests use a stand-in segmenter. No model, network or GPU is involved.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from typer.testing import CliRunner

from pixelfence.cli import app
from pixelfence.core import seam
from pixelfence.core.image import load_image, save_png
from pixelfence.vision import VisionError, available_segmenters, get_segmenter, shape_region

runner = CliRunner()


class FakeSegmenter:
    """Test double: 'finds' a fixed disc, whatever the box."""

    name = "fake"

    def __init__(self, centre=(50, 50), radius=12, result=None):
        self.centre, self.radius, self.result = centre, radius, result
        self.boxes = []

    def outline(self, image, box):
        self.boxes.append(box)
        if self.result is not None:
            return self.result, None
        yy, xx = np.mgrid[: image.shape[0], : image.shape[1]]
        disc = (xx - self.centre[0]) ** 2 + (yy - self.centre[1]) ** 2 <= self.radius**2
        return disc, 0.9


IMAGE = np.full((100, 100, 3), 200, dtype=np.uint8)
BOX = (30, 30, 70, 70)


def test_shaped_region_is_the_outline_and_stays_inside_the_box():
    mask, info = shape_region(IMAGE, [BOX], FakeSegmenter(), grow=0)
    assert mask[50, 50] and not mask[31, 31]  # the disc, not the box's corner
    assert info["status"] == "shaped" and info["method"] == "segmentation_model"
    assert info["regions"][0]["model_score"] == 0.9
    assert 0 < info["regions"][0]["kept_percent"] < 100


def test_an_outline_larger_than_the_box_is_cut_to_the_box():
    everything = np.ones((100, 100), dtype=bool)
    mask, info = shape_region(IMAGE, [BOX], FakeSegmenter(result=everything), grow=5)
    box = np.zeros((100, 100), dtype=bool)
    box[30:70, 30:70] = True
    assert (mask == box).all()  # never a pixel outside what the caller authorized
    assert info["regions"][0]["kept_percent"] == 100.0


def test_grow_widens_the_outline_but_not_past_the_box():
    tight, _ = shape_region(IMAGE, [BOX], FakeSegmenter(radius=18), grow=0)
    wide, _ = shape_region(IMAGE, [BOX], FakeSegmenter(radius=18), grow=4)
    assert wide.sum() > tight.sum() and (wide >= tight).all()
    assert not wide[:30].any() and not wide[:, 70:].any()


def test_no_object_is_reported_and_the_box_is_not_used_instead():
    nothing = np.zeros((100, 100), dtype=bool)
    mask, info = shape_region(IMAGE, [BOX], FakeSegmenter(result=nothing))
    assert mask is None and info["status"] == "not_found"
    assert info["regions"][0]["found"] is False


@pytest.mark.parametrize("bad", [np.ones((10, 10), dtype=bool), np.ones((100, 100), dtype=np.uint8)])
def test_a_malformed_outline_is_rejected(bad):
    with pytest.raises(VisionError):
        shape_region(IMAGE, [BOX], FakeSegmenter(result=bad))


def test_unknown_segmenter_is_an_error():
    assert "sam2-local" in available_segmenters()
    with pytest.raises(VisionError):
        get_segmenter("nope")


@pytest.fixture
def files(tmp_path, monkeypatch):
    fake = FakeSegmenter()
    monkeypatch.setattr("pixelfence.cli.get_segmenter", lambda name: fake)
    source, candidate = tmp_path / "o.png", tmp_path / "c.png"
    save_png(IMAGE, source)
    save_png(np.zeros_like(IMAGE), candidate)  # a model that changed everything
    return fake, source, candidate, tmp_path


def test_lock_with_object_shape_changes_only_the_outline(files):
    _fake, source, candidate, tmp = files
    out = runner.invoke(app, ["lock", str(source), str(candidate), "-o", str(tmp / "r.png"),
                              "--bbox", "30,30,70,70", "--shape", "object", "--shape-grow", "0",
                              "--region-out", str(tmp / "region.png")])
    assert out.exit_code == 0, out.output
    report = json.loads(out.stdout)
    assert report["outside_mask_changed_pixels"] == 0
    assert report["shape"]["model"] == "fake"
    result = load_image(tmp / "r.png")
    assert (result[50, 50] == 0).all()  # inside the disc: the edit
    assert (result[31, 31] == 200).all()  # box corner, outside the disc: untouched
    region = load_image(tmp / "region.png")[..., 0] > 127
    assert ((result[..., 0] == 0) == region).all()


def test_lock_writes_nothing_when_no_object_is_found(files):
    fake, source, candidate, tmp = files
    fake.result = np.zeros((100, 100), dtype=bool)
    out = runner.invoke(app, ["lock", str(source), str(candidate), "-o", str(tmp / "r.png"),
                              "--bbox", "30,30,70,70", "--shape", "object"])
    assert out.exit_code == 4
    assert not (tmp / "r.png").exists()
    assert json.loads(out.stdout[: out.stdout.rindex("}") + 1])["shape"]["status"] == "not_found"


def test_shape_option_is_validated(files):
    _fake, source, candidate, tmp = files
    base = ["lock", str(source), str(candidate), "-o", str(tmp / "r.png")]
    assert runner.invoke(app, [*base, "--bbox", "30,30,70,70", "--shape", "blob"]).exit_code == 2
    mask = tmp / "m.png"
    save_png(np.full((100, 100, 3), 255, dtype=np.uint8), mask)
    assert runner.invoke(app, [*base, "--mask", str(mask), "--shape", "object"]).exit_code == 2


def test_colour_match_ignores_edited_surroundings():
    """An edit that spills past the region must not be read as colour drift."""
    original = np.full((60, 60, 3), 120, dtype=np.uint8)
    candidate = original.copy()
    candidate[..., 2] = 250  # the model repainted everything blue, region and surroundings
    mask = np.zeros((60, 60), dtype=bool)
    mask[20:40, 20:40] = True
    assert seam.estimate_color_offset(original, candidate, mask) == [0, 0, 0]
    corrected, offset = seam.match_color(original, candidate, mask)
    assert offset == [0, 0, 0] and (corrected == candidate).all()


def test_colour_match_still_measures_drift_beside_a_partial_spill():
    original = np.full((60, 60, 3), 120, dtype=np.uint8)
    candidate = original + 6  # even drift of 6 everywhere
    candidate[:, :24] = 10  # plus a strong edit covering part of the surroundings
    mask = np.zeros((60, 60), dtype=bool)
    mask[20:40, 20:40] = True
    assert seam.estimate_color_offset(original, candidate, mask) == [6, 6, 6]
