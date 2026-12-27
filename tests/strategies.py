"""Hypothesis strategies shared by the tests."""

import numpy as np
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

sizes = st.integers(min_value=1, max_value=20)
channels = st.sampled_from([3, 4])


@st.composite
def images(draw, h=None, w=None, c=None):
    h = draw(sizes) if h is None else h
    w = draw(sizes) if w is None else w
    c = draw(channels) if c is None else c
    return draw(hnp.arrays(np.uint8, (h, w, c)))


@st.composite
def masks(draw, h=None, w=None):
    h = draw(sizes) if h is None else h
    w = draw(sizes) if w is None else w
    return draw(hnp.arrays(np.bool_, (h, w)))


@st.composite
def edit_cases(draw):
    """An original, an unrelated candidate of the same shape, and a mask."""
    h, w, c = draw(sizes), draw(sizes), draw(channels)
    return draw(images(h, w, c)), draw(images(h, w, c)), draw(masks(h, w))
