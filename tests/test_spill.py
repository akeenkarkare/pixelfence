"""Spill detection: clear changes the region cut off, and the proposal."""

import json

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from pixelfence import lock_edit
from pixelfence.cli import app
from pixelfence.core import masks
from pixelfence.core.spill import detect_spill
from pixelfence.providers import Candidate, generate_and_lock

SHAPE = (120, 200, 3)
BOX = (40, 40, 100, 80)


def _original():
    return np.full(SHAPE, 200, dtype=np.uint8)


def _mask():
    return masks.from_bbox(SHAPE, BOX)


def _paint(image, box, value=40):
    x0, y0, x1, y1 = box
    image[y0:y1, x0:x1] = value
    return image


def test_edit_inside_the_region_is_contained():
    candidate = _paint(_original(), (50, 50, 90, 70))
    report, proposed = detect_spill(_original(), candidate, _mask())
    assert report["status"] == "contained"
    assert report["dependencies"] == []
    assert report["proposal"]["added_pixels"] == 0
    assert np.array_equal(proposed, _mask())


def test_edit_wider_than_the_region_is_cut_off_and_a_larger_region_is_proposed():
    candidate = _paint(_original(), (50, 50, 130, 70))  # runs 30 px past the right edge
    report, proposed = detect_spill(_original(), candidate, _mask(), margin=4)
    assert report["status"] == "cut_off"
    assert report["cut_off_pixels"] == 30 * 20
    dependency = report["dependencies"][0]
    assert dependency["kind"] == "cut_off" and dependency["box"] == [100, 50, 130, 70]
    assert dependency["in_proposal"] is True
    assert report["proposal"]["applied"] is False
    # The proposal covers the whole change plus the margin, and keeps the region.
    assert proposed[50:70, 100:130].all() and proposed[_mask()].all()
    assert report["proposal"]["bbox"] == [40, 40, 134, 80]


def test_separate_change_is_reported_as_detached_and_not_proposed_by_default():
    candidate = _paint(_original(), (50, 50, 90, 70))
    _paint(candidate, (150, 90, 170, 110))  # e.g. a shadow somewhere else
    report, proposed = detect_spill(_original(), candidate, _mask())
    assert report["status"] == "detached_changes"
    assert report["cut_off_pixels"] == 0 and report["detached_pixels"] == 400
    assert report["dependencies"][0]["kind"] == "detached"
    assert report["dependencies"][0]["in_proposal"] is False
    assert np.array_equal(proposed, _mask())

    report, proposed = detect_spill(_original(), candidate, _mask(), include_detached=True)
    assert report["dependencies"][0]["in_proposal"] is True
    assert proposed[90:110, 150:170].all()


def test_uniform_drift_and_grain_are_not_spill():
    rng = np.random.default_rng(0)
    candidate = _original().astype(np.int16) + 30  # whole image 30 levels brighter
    candidate += rng.integers(-3, 4, size=SHAPE)
    candidate = np.clip(candidate, 0, 255).astype(np.uint8)
    # Isolated bright specks, like resampling noise.
    candidate[5, 5] = 0
    candidate[100, 180] = 0
    _paint(candidate, (50, 50, 90, 70))
    report, _ = detect_spill(_original(), candidate, _mask())
    assert report["status"] == "contained"


def test_proposal_never_includes_protected_pixels():
    candidate = _paint(_original(), (50, 50, 130, 70))
    protected = masks.from_bbox(SHAPE, (110, 0, 200, 120))
    report, proposed = detect_spill(_original(), candidate, _mask(), protected=protected)
    assert report["status"] == "cut_off"
    assert report["dependencies"][0]["overlaps_protected"] is True
    assert not (proposed & protected).any()


def test_lock_reports_spill_but_never_enlarges_the_region():
    original = _original()
    candidate = _paint(_original(), (50, 50, 130, 70))
    result = lock_edit(original, candidate, _mask())
    assert result.report["status"] == "success"
    assert result.report["outside_mask_changed_pixels"] == 0
    assert result.report["spill"]["status"] == "cut_off"
    # Outside the requested region the image is still the original.
    outside = ~_mask()
    assert np.array_equal(result.image[outside], original[outside])
    assert result.proposed_mask[60, 120] and not _mask()[60, 120]

    # Accepting the proposal is an explicit second lock.
    second = lock_edit(original, candidate, result.proposed_mask)
    assert second.report["spill"]["status"] == "contained"
    assert np.array_equal(second.image, candidate)


class _ImprovingProvider:
    """Test double, not an AI model: spills on the first seed, fits on the next."""

    name = "improving"

    def __init__(self):
        self.seed = 7
        self.seeds_seen = []

    def edit(self, image, instruction, mask=None):
        self.seeds_seen.append(self.seed)
        right = 130 if self.seed == 7 else 90
        out = _paint(image.copy(), (50, 50, right, 70))
        return Candidate(image=out, provider=self.name, model="test-double")


def test_retry_stops_at_the_first_attempt_that_fits():
    provider = _ImprovingProvider()
    result, _ = generate_and_lock(_original(), "widen", _mask(), provider, attempts=3)
    assert provider.seeds_seen == [7, 8]
    assert provider.seed == 7  # restored
    attempts = result.report["attempts"]
    assert attempts["chosen"] == 2 and len(attempts["tried"]) == 2
    assert attempts["tried"][0]["cut_off_pixels"] > 0
    assert result.report["spill"]["status"] == "contained"


def test_single_attempt_keeps_the_cut_off_edit_and_says_so():
    provider = _ImprovingProvider()
    result, _ = generate_and_lock(_original(), "widen", _mask(), provider)
    assert provider.seeds_seen == [7]
    assert result.report["spill"]["status"] == "cut_off"
    assert result.report["status"] == "success"


@pytest.mark.parametrize("bad", [0, 9, True, 1.5])
def test_attempts_must_be_a_small_integer(bad):
    from pixelfence.providers import ProviderError

    with pytest.raises(ProviderError):
        generate_and_lock(_original(), "x", _mask(), _ImprovingProvider(), attempts=bad)


def test_cli_writes_the_proposed_mask_and_it_can_be_used_to_lock_again(tmp_path):
    original, candidate = tmp_path / "o.png", tmp_path / "c.png"
    Image.fromarray(_original()).save(original)
    Image.fromarray(_paint(_original(), (50, 50, 130, 70))).save(candidate)
    proposal = tmp_path / "proposal.png"
    runner = CliRunner()
    first = runner.invoke(
        app,
        ["lock", str(original), str(candidate), "-o", str(tmp_path / "a.png"),
         "--bbox", "40,40,100,80", "--proposed-mask", str(proposal)],
    )
    assert first.exit_code == 0, first.output
    assert json.loads(first.stdout)["spill"]["status"] == "cut_off"

    second = runner.invoke(
        app,
        ["lock", str(original), str(candidate), "-o", str(tmp_path / "b.png"), "--mask", str(proposal)],
    )
    assert second.exit_code == 0, second.output
    assert json.loads(second.stdout)["spill"]["status"] == "contained"


def test_nearby_strokes_of_a_cut_off_change_are_proposed_together():
    candidate = _paint(_original(), (50, 50, 106, 70))  # crosses the right edge
    _paint(candidate, (111, 50, 118, 70))  # a second stroke 5 px further on
    _paint(candidate, (160, 50, 170, 70))  # something unrelated, far away
    report, proposed = detect_spill(_original(), candidate, _mask())
    kinds = {tuple(d["box"]): d["kind"] for d in report["dependencies"]}
    assert kinds[(100, 50, 106, 70)] == "cut_off"
    assert kinds[(111, 50, 118, 70)] == "cut_off"
    assert kinds[(160, 50, 170, 70)] == "detached"
    assert proposed[60, 117] and not proposed[60, 165]
