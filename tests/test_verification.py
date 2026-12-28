import numpy as np
import pytest
from hypothesis import given

from pixelfence import DimensionMismatchError, PreservationError, composite, diff_image, verify
from pixelfence import masks as M
from pixelfence.core.verification import (
    AUTHORIZED_COLOR,
    UNAUTHORIZED_COLOR,
    changed_regions,
    ensure_preserved,
)
from strategies import edit_cases, masks


def _images():
    original = np.zeros((10, 10, 3), dtype=np.uint8)
    edited = original.copy()
    edited[2:4, 2:5] = 255      # 6 pixels
    edited[7:9, 6:8] = 128      # 4 pixels
    return original, edited


def test_report_counts_and_regions():
    original, edited = _images()
    mask = M.union(M.from_bbox(original.shape, (2, 2, 5, 4)), M.from_bbox(original.shape, (6, 7, 8, 9)))
    report = verify(original, edited, mask)
    assert report.status == "success" and report.preservation_verified
    assert report.outside_mask_changed_pixels == 0
    assert report.total_changed_pixels == 10
    assert report.changed_pixels_percent == 10.0
    assert report.authorized_pixels == 10
    assert report.authorized_coverage_percent == 100.0
    assert report.changed_region_count == 2
    assert report.changed_regions == [(2, 2, 5, 4), (6, 7, 8, 9)]
    assert report.semantic_verification == "not_verified"
    assert report.reversible == "not_verified"
    assert report.source_hash != report.result_hash


def test_unauthorized_changes_are_detected():
    original, edited = _images()
    mask = M.from_bbox(original.shape, (2, 2, 5, 4))
    report = verify(original, edited, mask)
    assert report.status == "failed" and not report.preservation_verified
    assert report.outside_mask_changed_pixels == 4
    with pytest.raises(PreservationError):
        ensure_preserved(original, edited, mask)


def test_single_channel_single_pixel_change_is_detected():
    original = np.zeros((5, 5, 4), dtype=np.uint8)
    edited = original.copy()
    edited[4, 4, 3] = 1
    report = verify(original, edited, np.zeros((5, 5), dtype=bool))
    assert report.outside_mask_changed_pixels == 1
    assert report.changed_regions == [(4, 4, 5, 5)]


def test_without_a_mask_preservation_is_not_verified():
    original, edited = _images()
    report = verify(original, edited)
    assert report.status == "not_verified"
    assert report.preservation_verified is False
    assert report.outside_mask_changed_pixels is None
    assert report.total_changed_pixels == 10


def test_identical_images():
    original, _ = _images()
    report = verify(original, original.copy(), np.zeros((10, 10), dtype=bool))
    assert report.status == "success"
    assert report.total_changed_pixels == 0 and report.changed_regions == []


def test_shape_mismatch_is_rejected():
    original, _ = _images()
    with pytest.raises(DimensionMismatchError):
        verify(original, np.zeros((10, 11, 3), dtype=np.uint8))


@given(edit_cases())
def test_composite_output_always_verifies(case):
    original, candidate, mask = case
    report = verify(original, composite(original, candidate, mask), mask)
    assert report.status == "success"
    assert report.outside_mask_changed_pixels == 0


@given(masks())
def test_changed_regions_cover_exactly_the_mask(mask):
    boxes = changed_regions(mask)
    covered = np.zeros_like(mask)
    for x0, y0, x1, y1 in boxes:
        assert mask[y0:y1, x0:x1].any()
        covered[y0:y1, x0:x1] = True
    assert not np.any(mask & ~covered)
    assert (len(boxes) == 0) == (not mask.any())


def test_diagonal_pixels_form_one_region():
    mask = np.eye(4, dtype=bool)
    assert changed_regions(mask) == [(0, 0, 4, 4)]


def test_diff_image_colours():
    original, edited = _images()
    mask = M.from_bbox(original.shape, (2, 2, 5, 4))
    out = diff_image(original, edited, mask)
    assert out.shape == (10, 10, 3) and out.dtype == np.uint8
    assert tuple(out[2, 2]) == AUTHORIZED_COLOR
    assert tuple(out[7, 6]) == UNAUTHORIZED_COLOR
    assert tuple(out[0, 0]) not in (AUTHORIZED_COLOR, UNAUTHORIZED_COLOR)
    assert tuple(diff_image(original, edited)[7, 6]) == AUTHORIZED_COLOR
