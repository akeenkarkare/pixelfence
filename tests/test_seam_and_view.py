import numpy as np
import pytest
from hypothesis import given

from pixelfence import InvalidMaskError, composite, lock_edit, verify
from pixelfence import masks as M
from pixelfence.core import seam
from pixelfence.core.view import padded_box, render_view
from strategies import edit_cases

SHAPE = (60, 80, 3)
BOX = (20, 15, 60, 45)


def _scene(drift=(0, 0, 6), noise=0):
    """Flat background; the candidate redraws a blob in the box and drifts everywhere."""
    original = np.full(SHAPE, (240, 230, 220), dtype=np.uint8)
    original[25:35, 30:50] = (200, 40, 40)
    candidate = original.astype(np.int16)
    candidate[25:35, 30:50] = (40, 40, 200)  # the wanted edit, well inside the box
    candidate += np.array(drift, dtype=np.int16)
    if noise:
        candidate += np.random.default_rng(0).integers(-noise, noise + 1, SHAPE)
    return original, np.clip(candidate, 0, 255).astype(np.uint8), M.from_bbox(SHAPE, BOX)


def test_colour_drift_is_reported_as_a_seam_risk():
    original, candidate, mask = _scene(drift=(0, 0, 6))
    report = seam.seam_report(original, candidate, mask)
    assert report["edge_color_shift"] == 6.0
    assert report["risk"] == "high"
    assert any("match_color" in line for line in report["advice"])
    assert report["edge_changed_percent"] == 0.0


def test_noise_alone_is_not_a_seam():
    original, candidate, mask = _scene(drift=(0, 0, 0), noise=3)
    report = seam.seam_report(original, candidate, mask)
    assert report["risk"] == "low" and report["advice"] == []


def test_a_region_that_cuts_through_the_edit_is_flagged():
    original, candidate, _ = _scene(drift=(0, 0, 0))
    tight = M.from_bbox(SHAPE, (35, 20, 45, 40))  # crosses the redrawn blob
    report = seam.seam_report(original, candidate, tight)
    assert report["edge_changed_percent"] > 25 and report["risk"] == "high"
    assert any("Enlarge the region" in line for line in report["advice"])


def test_match_color_removes_drift_but_keeps_the_edit():
    original, candidate, mask = _scene(drift=(-4, 2, 6), noise=2)
    corrected, offset = seam.match_color(original, candidate, mask)
    assert offset == [-4, 2, 6]
    assert np.array_equal(corrected[~mask], candidate[~mask])  # only the region is altered
    after = seam.seam_report(original, corrected, mask)
    assert after["edge_color_shift"] == 0.0 and after["risk"] == "low"
    # The blob is still the edited colour, to within the noise.
    assert np.abs(corrected[30, 40].astype(int) - (40, 40, 200)).max() <= 2
    # And the background inside the region is back to the original shade.
    assert np.abs(corrected[17, 22].astype(int) - original[17, 22].astype(int)).max() <= 2


def test_match_color_edge_cases():
    original, candidate, _ = _scene()
    everything = M.full(SHAPE)
    same, offset = seam.match_color(original, candidate, everything)  # nothing to compare with
    assert offset == [0, 0, 0] and same is candidate
    assert seam.seam_report(original, candidate, everything)["edge_pixels"] == 0
    rgba_o = np.zeros((20, 20, 4), dtype=np.uint8)
    rgba_c = rgba_o + np.array([5, 5, 5, 9], dtype=np.uint8)
    assert seam.estimate_color_offset(rgba_o, rgba_c, M.from_bbox(rgba_o.shape, (5, 5, 15, 15))) == [5, 5, 5, 0]


@given(edit_cases())
def test_match_color_never_breaks_the_guarantee(case):
    original, candidate, mask = case
    result = lock_edit(original, candidate, mask, match_color=True, feather=1)
    assert np.array_equal(result.image[~mask], original[~mask])
    assert verify(original, result.image, mask).status == "success"
    assert result.report["seam"]["risk"] in ("low", "medium", "high")
    assert len(result.report["color_offset_removed"]) == original.shape[2]


def test_lock_edit_reports_seam_and_fixes_it_with_match_color():
    original, candidate, mask = _scene(drift=(0, 0, 6), noise=3)
    plain = lock_edit(original, candidate, mask)
    assert plain.report["seam"]["risk"] == "high"
    assert "color_offset_removed" not in plain.report
    fixed = lock_edit(original, candidate, mask, match_color=True)
    assert fixed.report["seam"]["risk"] == "low"
    assert fixed.report["color_offset_removed"] == [0, 0, 6]
    # Background inside the region now matches the surrounding original shade.
    inside_background = fixed.image[16:24, 21:59].astype(int).mean(axis=(0, 1))
    assert np.abs(inside_background - (240, 230, 220)).max() < 1
    assert np.array_equal(composite(original, fixed.image, mask), fixed.image)


def test_min_change_removes_grain_and_keeps_the_edit():
    original, candidate, mask = _scene(drift=(0, 0, 6), noise=3)
    grainy = lock_edit(original, candidate, mask, match_color=True)
    clean = lock_edit(original, candidate, mask, match_color=True, min_change=16)
    blob = np.zeros(SHAPE[:2], dtype=bool)
    blob[24:36, 29:51] = True  # the redrawn blob plus the one-pixel grow
    background = mask & ~blob
    assert np.any(grainy.image[background] != original[background])
    assert np.array_equal(clean.image[background], original[background])  # grain gone, exactly
    assert np.abs(clean.image[30, 40].astype(int) - (40, 40, 200)).max() <= 3  # edit kept
    assert np.array_equal(clean.image[~mask], original[~mask])
    assert clean.report["min_change"] == 16 and "min_change" not in grainy.report
    assert clean.report["total_changed_pixels"] < grainy.report["total_changed_pixels"]
    assert clean.report["seam"]["risk"] == "low"
    assert clean.report["reversible"] == "passed"


def test_keep_significant_validation_and_soft_edges():
    original = np.zeros((9, 9, 3), dtype=np.uint8)
    candidate = original.copy()
    candidate[4, 4] = 200
    candidate[4, 5] = 5  # a faint soft edge next to the real change
    candidate[0, 0] = 5  # faint noise far away
    kept = seam.keep_significant(original, candidate, M.full(original.shape), 16)
    assert kept[4, 4, 0] == 200 and kept[4, 5, 0] == 5 and kept[0, 0, 0] == 0
    for bad in (0, 255, -3, 1.5, True):
        with pytest.raises(InvalidMaskError):
            seam.keep_significant(original, candidate, M.full(original.shape), bad)
    with pytest.raises(InvalidMaskError):
        lock_edit(original, candidate, M.full(original.shape), min_change=-1)


@given(edit_cases())
def test_min_change_never_breaks_the_guarantee(case):
    original, candidate, mask = case
    result = lock_edit(original, candidate, mask, match_color=True, min_change=20, feather=2)
    assert np.array_equal(result.image[~mask], original[~mask])
    assert verify(original, result.image, mask).status == "success"


def test_diff_image_min_difference_hides_faint_changes():
    from pixelfence import diff_image
    from pixelfence.core.verification import AUTHORIZED_COLOR

    original, candidate, _ = _scene(drift=(0, 0, 6), noise=0)
    everything = diff_image(original, candidate)
    thinned = diff_image(original, candidate, min_difference=24)
    assert tuple(everything[2, 2]) == AUTHORIZED_COLOR
    assert tuple(thinned[2, 2]) != AUTHORIZED_COLOR and tuple(thinned[30, 40]) == AUTHORIZED_COLOR
    with pytest.raises(InvalidMaskError):
        diff_image(original, candidate, min_difference=300)


def test_view_is_unchanged_when_nothing_is_asked():
    image = np.random.default_rng(1).integers(0, 256, (30, 40, 3), dtype=np.uint8)
    view, info = render_view(image)
    assert np.array_equal(view, image)
    assert info == {"shown_region": [0, 0, 40, 30], "scale": 1.0, "grid": None}


def test_crop_zooms_with_hard_pixel_edges():
    image = np.random.default_rng(1).integers(0, 256, (30, 40, 3), dtype=np.uint8)
    view, info = render_view(image, crop=(10, 5, 20, 15))
    assert info["shown_region"] == [10, 5, 20, 15] and info["scale"] == 16.0
    assert view.shape == (160, 160, 3)
    assert np.array_equal(view[::16, ::16], image[5:15, 10:20])
    with pytest.raises(InvalidMaskError):
        render_view(image, crop=(10, 5, 100, 15))


def test_large_images_are_scaled_down_and_alpha_is_flattened():
    big = np.zeros((300, 2000, 3), dtype=np.uint8)
    view, info = render_view(big)
    assert view.shape == (154, 1024, 3) and info["scale"] == 0.512
    clear = np.zeros((4, 4, 4), dtype=np.uint8)
    assert np.all(render_view(clear)[0] == 255)


def test_grid_draws_labelled_lines():
    image = np.full((100, 200, 3), 128, dtype=np.uint8)
    view, info = render_view(image, grid=50)
    assert info["grid"] == 50 and info["scale"] == 5.0
    assert not np.all(view == 128)
    assert tuple(view[300, 250]) == (0, 200, 255)  # the line at x=50, away from labels
    with pytest.raises(InvalidMaskError):
        render_view(image, grid=2)
    with pytest.raises(InvalidMaskError):
        render_view(image, grid=-5)


def test_padded_box_is_clamped():
    assert padded_box([10, 10, 30, 20], (100, 100)) == [0, 0, 42, 32]
    assert padded_box([0, 0, 100, 100], (100, 100)) == [0, 0, 100, 100]
