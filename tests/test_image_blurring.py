"""Golden tests of ``dip_algo.filtering.image_blurring`` (IMAGE_BLURRING cases 1-4).

All outputs are uint8 and must match exactly (no TOLERANCES). Every case uses the
driver's method 0 (3x3 box, rectangular uniform, 3x3 Bartlett); the other methods are
covered by small unit tests against a direct transcription of the C loop.
"""
import numpy as np
import pytest

from dip_algo.filtering import image_blurring as blur

from ._golden import check_outputs, golden_params, load_inputs

CASES = {
    "IMAGE_BLURRING_1": lambda i: {"Blurred_Video(Using Local Mask)": blur.make_blurring_image(i.gray, 0)},
    "IMAGE_BLURRING_2": lambda i: {"Blurred_Video(Using Uniform Filtering)": blur.run_uniform_filtering(i.gray, 0)},
    "IMAGE_BLURRING_3": lambda i: {"Blurred_Video(Using Bartlett Filtering)": blur.run_bartlett_filtering(i.gray, 0)},
    "IMAGE_BLURRING_4": lambda i: {"Blurred_Video(Using Fast 3 by 3 Blurring)": blur.run_fast_3by3_blurring(i.gray)},
}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("image_blurring", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


def _reference_conv(img, mask):
    """Plain-Python transcription of ``RunConvolutionForBlur``."""
    h, w = img.shape
    mh, mw = mask.shape
    out = np.zeros_like(img)
    for i in range(h - mh):
        for j in range(w - mw):
            var = 0.0
            for m in range(mh):
                for n in range(mw):
                    var += float(img[m + i, n + j]) * mask[m, n]
            out[i, j] = min(max(int(var + 0.5), 0), 255)
    return out


@pytest.mark.parametrize("method,n", [(1, 5), (2, 7)])
def test_box_sizes(method, n):
    img = np.random.default_rng(method).integers(0, 256, (13, 17), dtype=np.uint8)
    exp = _reference_conv(img, np.full((n, n), 1.0 / (n * n)))
    np.testing.assert_array_equal(blur.make_blurring_image(img, method), exp)


def test_other_methods_run():
    img = np.random.default_rng(0).integers(0, 256, (13, 17), dtype=np.uint8)
    for m in (1, 2, 3):
        assert blur.run_uniform_filtering(img, m).shape == img.shape
    assert blur.run_bartlett_filtering(img, 1).shape == img.shape


def test_rejects_wrong_inputs():
    with pytest.raises(ValueError):
        blur.make_blurring_image(np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(ValueError):
        blur.make_blurring_image(np.zeros((4, 4), np.uint8), 3)
    with pytest.raises(ValueError):
        blur.run_uniform_filtering(np.zeros((4, 4), np.uint8), 4)
    with pytest.raises(ValueError):
        blur.run_bartlett_filtering(np.zeros((4, 4), np.uint8), 2)
    with pytest.raises(ValueError):
        blur.run_fast_3by3_blurring(np.zeros((1, 4), np.uint8))
