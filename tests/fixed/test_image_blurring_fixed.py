"""Evidence for the mask blurs of image_blurring with ``compat="fixed"``.

Hand-computed small inputs, and cv2.filter2D (correlation with the mask anchored at its center,
the same definition) on the pixels where the window fits; the other pixels must be 0.
"""
import cv2
import numpy as np
import pytest

from dip_algo.filtering import image_blurring as b


def test_hand_box3_center_and_last_window():
    # 5x5 zeros, 90 at (1, 1): a 3x3 box mean is 10 for the four windows that contain it.
    img = np.zeros((5, 5), np.uint8)
    img[1, 1] = 90
    fixed = np.zeros((5, 5), np.uint8)
    fixed[1:3, 1:3] = 10          # window centers (1..2, 1..2)
    original = np.zeros((5, 5), np.uint8)
    original[0:2, 0:2] = 10       # stored at the windows' top-left corners
    assert (b.make_blurring_image(img, 0, compat="fixed") == fixed).all()
    assert (b.make_blurring_image(img, 0) == original).all()
    # 90 at the bottom-right corner: only the last window (center (3, 3)) contains it, and
    # the original skips that window.
    img = np.zeros((5, 5), np.uint8)
    img[4, 4] = 90
    fixed = np.zeros((5, 5), np.uint8)
    fixed[3, 3] = 10
    assert (b.make_blurring_image(img, 0, compat="fixed") == fixed).all()
    assert not b.make_blurring_image(img, 0).any()


def test_pyramidal_mask():
    weights, div = b._PYRAMIDAL_FIXED
    mask = np.array(weights).reshape(5, 5)
    assert (mask == mask[::-1]).all() and (mask == mask[:, ::-1]).all() and (mask == mask.T).all()
    assert mask.sum() == div == 25.0
    # A constant image stays constant where the window fits (the original gives 100 * 27 / 25).
    img = np.full((9, 11), 100, np.uint8)
    assert (b.run_uniform_filtering(img, 3, compat="fixed")[2:-2, 2:-2] == 100).all()
    assert (b.run_uniform_filtering(img, 3)[:4, :6] == 108).all()


def _box(n):
    return np.full((n, n), 1.0 / (n * n))


def _outer(v):
    m = np.outer(v, v)
    return m / m.sum()


MASKS = {
    "box3": (lambda i: b.make_blurring_image(i, 0, compat="fixed"), _box(3)),
    "box5": (lambda i: b.make_blurring_image(i, 1, compat="fixed"), _box(5)),
    "box7": (lambda i: b.make_blurring_image(i, 2, compat="fixed"), _box(7)),
    "rectangular": (lambda i: b.run_uniform_filtering(i, 0, compat="fixed"), _box(5)),
    "circular": (lambda i: b.run_uniform_filtering(i, 1, compat="fixed"),
                 np.array([[0, 1, 1, 1, 0]] + [[1] * 5] * 3 + [[0, 1, 1, 1, 0]]) / 25.0),
    "triangular": (lambda i: b.run_uniform_filtering(i, 2, compat="fixed"), np.outer([1, 2, 3, 2, 1], [1, 2, 3, 2, 1]) / 81.0),
    "pyramidal": (lambda i: b.run_uniform_filtering(i, 3, compat="fixed"),
                  np.array([[0, 0, 1, 0, 0], [0, 2, 2, 2, 0], [1, 2, 5, 2, 1], [0, 2, 2, 2, 0], [0, 0, 1, 0, 0]]) / 25.0),
    "bartlett3": (lambda i: b.run_bartlett_filtering(i, 0, compat="fixed"), _outer([1, 2, 1])),
    "bartlett5": (lambda i: b.run_bartlett_filtering(i, 1, compat="fixed"), _outer([1, 2, 3, 2, 1])),
}


@pytest.mark.parametrize("shape", [(5, 7), (17, 33), (47, 63)])
@pytest.mark.parametrize("name", MASKS)
def test_same_definition_cv2_filter2d(name, shape):
    fn, mask = MASKS[name]
    img = np.random.default_rng(shape[0] * 7 + len(name)).integers(0, 256, shape, dtype=np.uint8)
    got = fn(img)
    r = mask.shape[0] // 2
    ref = cv2.filter2D(img.astype(np.float64), cv2.CV_64F, mask)
    ref = np.clip(np.floor(ref + 0.5), 0, 255).astype(np.uint8)   # (int)(v + 0.5), SAT_UCHAR
    inner = got[r:shape[0] - r, r:shape[1] - r]
    np.testing.assert_array_equal(inner, ref[r:shape[0] - r, r:shape[1] - r])
    border = got.copy()
    border[r:shape[0] - r, r:shape[1] - r] = 0
    assert not border.any()
    # run_convolution_for_blur with the same mask gives the same result
    np.testing.assert_array_equal(b.run_convolution_for_blur(img, mask, compat="fixed"), got)
