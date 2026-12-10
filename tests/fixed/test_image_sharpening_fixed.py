"""Evidence for image_sharpening with ``compat="fixed"``.

Hand-computed small inputs, and cv2.filter2D (correlation with the mask anchored at its center,
the same definition) on the pixels where the window fits; the other pixels must be 0.
"""
import cv2
import numpy as np
import pytest

from dip_algo.filtering import image_sharpening as sh
from dip_algo.filtering.image_blurring import run_convolution_for_blur

PLAIN = sh.ImageSharpeningConfig(ENHANCE_RESULT=0)


def _impulse(value, background=0):
    img = np.full((5, 5), background, np.uint8)
    img[2, 2] = value
    return img


def test_hand_high_boost():
    # Definition A * f - (3x3 mean of f), A = 1.5. 90 at (2, 2):
    #   window centered at (2, 2): 1.5 * 90 - 90 / 9 = 125
    #   windows next to it: 0 - 90 / 9 = -10 (clamped to 0)
    fixed = np.zeros((5, 5), np.uint8)
    fixed[2, 2] = 125
    assert (sh.run_high_boost_filtering(_impulse(90), PLAIN, compat="fixed") == fixed).all()
    # 100 everywhere, 190 at (2, 2), A = 1.5 (fixed, centered windows 1..3):
    #   center: 1.5 * 190 - (8 * 100 + 190) / 9 = 285 - 110 = 175
    #   neighbors: 1.5 * 100 - 110 = 40
    want = np.zeros((5, 5), np.uint8)
    want[1:4, 1:4] = 40
    want[2, 2] = 175
    assert (sh.run_high_boost_filtering(_impulse(190, 100), PLAIN, compat="fixed") == want).all()
        # original: the 12.5 / 9 weight is the bottom-right one, so the window whose bottom-right
    # pixel is (2, 2) (top-left (0, 0)) gives 125, stored at (0, 0).
    original = np.zeros((5, 5), np.uint8)
    original[0, 0] = 125
    assert (sh.run_high_boost_filtering(_impulse(90), PLAIN) == original).all()
    # +128 only where computed (fixed) / everywhere (original)
    enhanced = np.zeros((5, 5), np.uint8)
    enhanced[1:4, 1:4] = 128
    enhanced[2, 2] = 253
    assert (sh.run_high_boost_filtering(_impulse(90), compat="fixed") == enhanced).all()
    assert (sh.run_high_boost_filtering(_impulse(90)) == np.where(original > 0, 253, 128)).all()


def test_hand_unsharp():
    # 50 everywhere, 140 at (2, 2). 3x3 box mean of every window that fits (centers 1..3):
    # (8 * 50 + 140) / 9 = 60. Difference clamped at 0: 80 at (2, 2), 0 elsewhere inside,
    # border 0 (not computed).
    temp, out = sh.run_unsharpening_filtering(_impulse(140, 50), 0, PLAIN, compat="fixed")
    t = np.zeros((5, 5), np.uint8)
    t[1:4, 1:4] = 60
    o = np.zeros((5, 5), np.uint8)
    o[2, 2] = 80
    assert (temp == t).all() and (out == o).all()
    # original: blur stored up-left, the uncomputed blur pixels are 0, so there the result is
    # the image itself.
    temp, out = sh.run_unsharpening_filtering(_impulse(140, 50), 0, PLAIN)
    assert (temp[:2, :2] == 60).all() and (temp[2:] == 0).all() and (temp[:, 2:] == 0).all()
    assert (out[2:, 2:] == _impulse(140, 50)[2:, 2:]).all()


MASKS = {f"sharpen{k}": (k, np.array(m).reshape(3, 3)) for k, m in enumerate([
    [1, -2, 1, -2, 5, -2, 1, -2, 1],
    [0, -1, 0, -1, 5, -1, 0, -1, 0],
    [-1, -1, -1, -1, 9, -1, -1, -1, -1],
    [1, 1, 1, 1, -7, 1, 1, 1, 1],
    [0, -1 / 6, 0, -1 / 6, 10 / 6, -1 / 6, 0, -1 / 6, 0],
    [0, -1 / 4, 0, -1 / 4, 8 / 4, -1 / 4, 0, -1 / 4, 0]])}


def _filter2d(img, mask):
    ref = cv2.filter2D(img.astype(np.float64), cv2.CV_64F, mask)
    return np.clip(np.floor(ref + 0.5), 0, 255).astype(np.uint8)   # (int)(v + 0.5), SAT_UCHAR


@pytest.mark.parametrize("shape", [(5, 7), (17, 33), (47, 63)])
@pytest.mark.parametrize("name", [*MASKS, "high_boost"])
def test_same_definition_cv2_filter2d(name, shape):
    img = np.random.default_rng(shape[0] * 11 + len(name)).integers(0, 256, shape, dtype=np.uint8)
    if name == "high_boost":
        mask = np.full((3, 3), -1.0 / 9)          # A * f - mean, A = 1.5
        mask[1, 1] = 1.5 - 1.0 / 9
        got = sh.run_high_boost_filtering(img, PLAIN, compat="fixed")
        enhanced = sh.run_high_boost_filtering(img, compat="fixed")
    else:
        k, mask = MASKS[name]
        got = sh.make_sharpening_image(img, k, compat="fixed")
        enhanced = None
    inner = (slice(1, shape[0] - 1), slice(1, shape[1] - 1))
    np.testing.assert_array_equal(got[inner], _filter2d(img, mask)[inner])
    border = got.copy()
    border[inner] = 0
    assert not border.any()
    if enhanced is not None:
        want = np.zeros(shape, np.uint8)
        want[inner] = np.minimum(got[inner].astype(int) + 128, 255)
        np.testing.assert_array_equal(enhanced, want)


@pytest.mark.parametrize("method", [0, 1, 2])
def test_unsharp_same_definition(method):
    n = 3 + 2 * method
    img = np.random.default_rng(method).integers(0, 256, (17, 33), dtype=np.uint8)
    temp, out = sh.run_unsharpening_filtering(img, method, PLAIN, compat="fixed")
    r = n // 2
    inner = (slice(r, 17 - r), slice(r, 33 - r))
    blur = _filter2d(img, np.full((n, n), 1.0 / (n * n)))
    np.testing.assert_array_equal(temp[inner], blur[inner])
    np.testing.assert_array_equal(out[inner], np.clip(img[inner].astype(int) - blur[inner], 0, 255))
    rest = out.copy()
    rest[inner] = 0
    assert not rest.any()


def test_high_boost_neighbor_weight_only_matters_for_alpha_not_1():
    """fixed uses -1/9 for the neighbors, the original -alpha/9: equal when alpha = 1."""
    img = np.random.default_rng(3).integers(0, 256, (17, 33), dtype=np.uint8)

    def centered_with_original_weights(alpha):
        mask = np.full((3, 3), -alpha / 9)
        mask[1, 1] = (9 * alpha - 1) / 9
        return run_convolution_for_blur(img, mask, compat="fixed")

    for alpha, same in ((1.0, True), (1.5, False), (2.0, False)):
        cfg = sh.ImageSharpeningConfig(ALPHA_VAL=alpha, ENHANCE_RESULT=0)
        got = sh.run_high_boost_filtering(img, cfg, compat="fixed")
        assert np.array_equal(got, centered_with_original_weights(alpha)) is same, alpha
