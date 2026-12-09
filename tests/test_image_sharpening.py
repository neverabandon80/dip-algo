"""Golden tests of ``dip_algo.filtering.image_sharpening`` (IMAGE_SHARPENING cases 1-3).

All outputs are uint8 and must match exactly (no TOLERANCES). The driver uses method 0
for cases 1 and 3; the other kernels are only checked for argument handling.
"""
import numpy as np
import pytest

from dip_algo.filtering import image_sharpening as sharp

from ._golden import check_outputs, golden_params, load_inputs

CASES = {
    "IMAGE_SHARPENING_1": lambda i: {"Sharpened_Video(Using 3 by 3 various mask types)": sharp.make_sharpening_image(i.gray, 0)},
    "IMAGE_SHARPENING_2": lambda i: {"High_Boosted_Video": sharp.run_high_boost_filtering(i.gray)},
    "IMAGE_SHARPENING_3": lambda i: {"UnSharpened Video": sharp.run_unsharpening_filtering(i.gray, 0)[1]},
}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("image_sharpening", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


def test_other_methods_run():
    img = np.random.default_rng(0).integers(0, 256, (9, 11), dtype=np.uint8)
    for m in range(1, 6):
        assert sharp.make_sharpening_image(img, m).shape == img.shape
    temp, res = sharp.run_unsharpening_filtering(img, 2, sharp.ImageSharpeningConfig(ENHANCE_RESULT=0))
    np.testing.assert_array_equal(res, np.clip(img.astype(int) - temp, 0, 255))


def test_rejects_wrong_inputs():
    with pytest.raises(ValueError):
        sharp.make_sharpening_image(np.zeros((4, 4), np.uint8), 6)
    with pytest.raises(ValueError):
        sharp.run_high_boost_filtering(np.zeros((4, 4), np.float32))
    with pytest.raises(ValueError):
        sharp.make_subtraction_image(np.zeros((4, 4), np.uint8), np.zeros((4, 5), np.uint8))
