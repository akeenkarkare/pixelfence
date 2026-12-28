import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pixelfence import (
    DimensionMismatchError,
    ImageFormatError,
    InvalidMaskError,
    composite,
)
from strategies import edit_cases, masks


@given(edit_cases())
def test_outside_mask_is_identical_and_inside_is_candidate(case):
    original, candidate, mask = case
    out = composite(original, candidate, mask)
    assert np.array_equal(out[~mask], original[~mask])
    assert np.array_equal(out[mask], candidate[mask])


@given(edit_cases(), st.integers(min_value=1, max_value=6))
def test_feathering_never_leaves_the_mask(case, feather):
    original, candidate, mask = case
    out = composite(original, candidate, mask, feather=feather)
    assert np.array_equal(out[~mask], original[~mask])
    lo = np.minimum(original, candidate)
    hi = np.maximum(original, candidate)
    assert np.all(out >= lo) and np.all(out <= hi)


@given(edit_cases(), st.data())
def test_protected_pixels_never_change(case, data):
    original, candidate, mask = case
    protected = data.draw(masks(*mask.shape))
    out = composite(original, candidate, mask, protected=protected)
    assert np.array_equal(out[protected], original[protected])
    assert np.array_equal(out[~mask], original[~mask])
    allowed = mask & ~protected
    assert np.array_equal(out[allowed], candidate[allowed])


@given(edit_cases())
def test_empty_and_full_masks(case):
    original, candidate, mask = case
    assert np.array_equal(composite(original, candidate, np.zeros_like(mask)), original)
    assert np.array_equal(composite(original, candidate, np.ones_like(mask)), candidate)


def test_original_is_not_mutated_and_may_be_read_only():
    original = np.full((4, 4, 3), 10, dtype=np.uint8)
    original.flags.writeable = False
    candidate = np.full((4, 4, 3), 200, dtype=np.uint8)
    mask = np.zeros((4, 4), dtype=bool)
    mask[1:3, 1:3] = True
    out = composite(original, candidate, mask)
    assert np.all(original == 10)
    assert out is not original
    assert out[1, 1, 0] == 200 and out[0, 0, 0] == 10


def test_feather_ramps_inwards():
    original = np.zeros((9, 9, 3), dtype=np.uint8)
    candidate = np.full((9, 9, 3), 200, dtype=np.uint8)
    mask = np.zeros((9, 9), dtype=bool)
    mask[1:8, 1:8] = True
    out = composite(original, candidate, mask, feather=2)
    assert out[0, 0, 0] == 0          # outside: untouched
    assert out[1, 1, 0] == 67         # edge pixel: 1/3 candidate
    assert out[2, 2, 0] == 133        # one pixel in: 2/3 candidate
    assert out[4, 4, 0] == 200        # deep inside: all candidate


def test_rejects_mismatched_dimensions():
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    mask = np.ones((4, 4), dtype=bool)
    with pytest.raises(DimensionMismatchError):
        composite(a, np.zeros((4, 5, 3), dtype=np.uint8), mask)
    with pytest.raises(DimensionMismatchError):
        composite(a, np.zeros((4, 4, 4), dtype=np.uint8), mask)
    with pytest.raises(DimensionMismatchError):
        composite(a, a, np.ones((5, 4), dtype=bool))


def test_rejects_invalid_inputs():
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    mask = np.ones((4, 4), dtype=bool)
    with pytest.raises(ImageFormatError):
        composite(a.astype(np.float32), a, mask)
    with pytest.raises(ImageFormatError):
        composite(a[..., 0], a[..., 0], mask)
    with pytest.raises(InvalidMaskError):
        composite(a, a, np.full((4, 4), 0.5))
    with pytest.raises(InvalidMaskError):
        composite(a, a, np.full((4, 4), 128, dtype=np.uint8))
    with pytest.raises(InvalidMaskError):
        composite(a, a, mask, feather=-1)
