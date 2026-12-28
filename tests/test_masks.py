import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from PIL import Image

from pixelfence import DimensionMismatchError, InvalidMaskError
from pixelfence import masks as M
from strategies import masks

SHAPE = (10, 12)


def test_bbox_is_exclusive_at_the_far_edge():
    mask = M.from_bbox(SHAPE, (2, 3, 5, 7))
    assert mask.sum() == 3 * 4
    assert mask[3, 2] and mask[6, 4]
    assert not mask[7, 4] and not mask[3, 5]


@pytest.mark.parametrize("box", [(0, 0, 0, 5), (5, 5, 2, 8), (-1, 0, 4, 4), (0, 0, 13, 4), (0, 0, 4, 11)])
def test_bbox_rejects_empty_or_out_of_bounds(box):
    with pytest.raises(InvalidMaskError):
        M.from_bbox(SHAPE, box)


def test_polygon():
    mask = M.from_polygon(SHAPE, [(1, 1), (8, 1), (8, 6), (1, 6)])
    assert mask[3, 4] and not mask[8, 10]
    with pytest.raises(InvalidMaskError):
        M.from_polygon(SHAPE, [(0, 0), (1, 1)])


def test_union_intersection_subtract():
    a = M.from_bbox(SHAPE, (0, 0, 6, 6))
    b = M.from_bbox(SHAPE, (4, 4, 10, 10))
    assert M.union(a, b).sum() == 36 + 36 - 4
    assert M.intersection(a, b).sum() == 4
    assert M.subtract(a, b).sum() == 32
    with pytest.raises(DimensionMismatchError):
        M.union(a, np.zeros((3, 3), dtype=bool))


def test_dilate_and_erode_by_one():
    mask = M.from_bbox(SHAPE, (4, 4, 7, 7))
    assert M.dilate(mask, 1).sum() == 25
    assert M.erode(mask, 1).sum() == 1
    assert M.erode(mask, 2).sum() == 0


def test_erode_does_not_treat_the_image_border_as_an_edge():
    assert M.erode(M.full(SHAPE), 3).all()


@given(masks(), st.integers(min_value=0, max_value=5))
def test_erode_is_subset_and_dilate_is_superset(mask, radius):
    eroded, dilated = M.erode(mask, radius), M.dilate(mask, radius)
    assert not np.any(eroded & ~mask)
    assert not np.any(mask & ~dilated)


@given(masks(), st.integers(min_value=0, max_value=5))
def test_feather_weights_are_zero_outside_and_positive_inside(mask, radius):
    depth, denominator = M.feather_weights(mask, radius)
    assert denominator == radius + 1
    assert np.all(depth[~mask] == 0)
    assert np.all(depth[mask] >= 1) and np.all(depth <= denominator)


def test_as_mask_accepts_binary_integers_only():
    assert M.as_mask(np.array([[0, 1]], dtype=np.uint8)).tolist() == [[False, True]]
    assert M.as_mask(np.array([[0, 255]], dtype=np.uint8)).tolist() == [[False, True]]
    with pytest.raises(InvalidMaskError):
        M.as_mask(np.array([[0, 1, 255]], dtype=np.uint8))
    with pytest.raises(InvalidMaskError):
        M.as_mask(np.zeros((2, 2, 1), dtype=bool))
    with pytest.raises(DimensionMismatchError):
        M.as_mask(np.zeros((2, 2), dtype=bool), (3, 2, 3))


def test_load_mask_requires_an_explicit_threshold_for_grey_masks(tmp_path):
    grey = np.array([[0, 100, 200, 255]], dtype=np.uint8)
    path = tmp_path / "grey.png"
    Image.fromarray(grey).save(path)
    with pytest.raises(InvalidMaskError):
        M.load_mask(path)
    assert M.load_mask(path, threshold=128).tolist() == [[False, False, True, True]]

    binary = tmp_path / "binary.png"
    Image.fromarray(np.array([[0, 255]], dtype=np.uint8)).save(binary)
    assert M.load_mask(binary).tolist() == [[False, True]]
    with pytest.raises(DimensionMismatchError):
        M.load_mask(binary, shape=(5, 5, 3))
