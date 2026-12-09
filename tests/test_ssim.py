"""Golden tests of ``dip_algo.metrics.ssim`` (IMAGE_QUALITY_ASSESSMENT cases 8 and 9); exact match.

"score" is the driver call (half-size image and its 5x5 Gaussian), "score_full" the same for the
full-size gray image (720x480: down-sampled by 2 before SSIM). The small inputs are below the
minimum size of MS-SSIM (the original returns infinity).
"""
import numpy as np
import pytest

from dip_algo.filtering import noise_removal as nr
from dip_algo.metrics import ssim

from ._golden import check_outputs, golden_params, load_inputs


def _case(*fns):
    def f(i):
        half = i.reduced_gray
        dist = nr.run_5by5_gaussian_filtering(half)
        return {"Half Size Distorted Video(Add Gaussian Blur)": dist,
                "score": np.array([[fn(half, dist) for fn in fns]])}
    return f


SCORES = {
    "IMAGE_QUALITY_ASSESSMENT_8": ssim.assess_quality_using_ssim,
    "IMAGE_QUALITY_ASSESSMENT_9": ssim.assess_quality_using_multi_scale_ssim,
}
CASES = {case: _case(fn) for case, fn in SCORES.items()}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("ssim", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


@pytest.mark.parametrize("case,in_dir,layout", golden_params("ssim", CASES))
def test_golden_full_size(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    dist = nr.run_5by5_gaussian_filtering(inp.gray)
    check_outputs({"score_full": np.array([[SCORES[case](inp.gray, dist)]])}, in_dir, man)


def test_identical_images():
    img = np.random.default_rng(0).integers(0, 256, (180, 190), dtype=np.uint8)
    for fn in SCORES.values():
        assert fn(img, img) == pytest.approx(1.0, abs=1e-6)


def test_too_small_images():
    img = np.zeros((10, 20), np.uint8)
    assert np.isnan(ssim.assess_quality_using_ssim(img, img))  # 0 / 0 window positions
    assert ssim.assess_quality_using_ssim(img[:9], img[:9]) == 0
    img = np.zeros((176, 176), np.uint8)
    assert np.isfinite(ssim.assess_quality_using_multi_scale_ssim(img, img))
    assert np.isinf(ssim.assess_quality_using_multi_scale_ssim(img[1:], img[1:]))


def test_errors():
    a = np.zeros((16, 16), np.uint8)
    for fn in SCORES.values():
        with pytest.raises(ValueError):
            fn(a, a[:8])
        with pytest.raises(ValueError):
            fn(a[:0], a[:0])
    with pytest.raises(ValueError):
        ssim.assess_quality_using_ssim(a, a, ssim.SsimConfig(F=17))
    with pytest.raises(ValueError):
        ssim.assess_quality_using_multi_scale_ssim(a, a, ssim.MultiScaleSsimConfig(SCALES=3))
